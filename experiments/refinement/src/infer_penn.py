"""First-box-assisted pose tracking. Only frame-zero box enters inference."""
from pathlib import Path
import argparse,json,time,sys
import cv2,numpy as np,mediapipe as mp
from scipy.io import loadmat
ROOT=Path(__file__).resolve().parents[3];BASELINES=ROOT/'experiments/refinement'

def run(split,mode,ids=None):
    if split=='final_test' and not (BASELINES/'locked_method.json').exists():
        raise RuntimeError('Final test requires a locked method and analysis plan.')
    records=json.loads((ROOT/'data/manifest.json' if split=='development' else BASELINES/'splits.json').read_text())
    records=[r for r in records if split=='development' or r['split']==split]
    if ids:records=[r for r in records if r['id'] in ids]
    out=BASELINES/'results/cache'/mode;out.mkdir(parents=True,exist_ok=True)
    opts=mp.tasks.vision.PoseLandmarkerOptions(base_options=mp.tasks.BaseOptions(model_asset_path=str(ROOT/'data/pose_landmarker_full.task')),running_mode=mp.tasks.vision.RunningMode.VIDEO,num_poses=1,min_pose_detection_confidence=.5,min_pose_presence_confidence=.5,min_tracking_confidence=.5)
    for r in records:
        sid=r['id'];target=out/f'{sid}.npz'
        if target.exists():continue
        files=sorted((ROOT/'data/Penn_Action/frames'/sid).glob('*.jpg'))
        label=loadmat(ROOT/'data/Penn_Action/labels'/f'{sid}.mat',squeeze_me=True)
        initial=np.asarray(label['bbox'][0],dtype=float)-1
        center=(initial[:2]+initial[2:])/2;initial_side=max(initial[2:]-initial[:2])*1.5;side=initial_side
        if not np.isfinite(side) or side<16:raise RuntimeError(f'Invalid initialization {sid}')
        n=len(files);xy=np.full((n,33,2),np.nan);world=np.full((n,33,3),np.nan);vis=np.zeros((n,33));times=[];rois=[]
        with mp.tasks.vision.PoseLandmarker.create_from_options(opts) as detector:
            for t,file in enumerate(files):
                start=time.perf_counter();im=cv2.cvtColor(cv2.imread(str(file)),cv2.COLOR_BGR2RGB);h,w=im.shape[:2]
                if mode=='full':image=im;left=top=0;scale=None
                else:
                    left,top=center-side/2;scale=side/512
                    affine=np.array([[512/side,0,-left*512/side],[0,512/side,-top*512/side]],dtype=np.float32)
                    image=cv2.warpAffine(im,affine,(512,512),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=(127,127,127))
                rois.append([float(left),float(top),float(side)])
                result=detector.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB,data=image),round(t*1000/30))
                if result.pose_landmarks:
                    points=np.array([[p.x,p.y] for p in result.pose_landmarks[0]])
                    xy[t]=points*[w,h] if mode=='full' else points*side+[left,top]
                    world[t]=[[p.x,p.y,p.z] for p in result.pose_world_landmarks[0]]
                    vis[t]=[p.visibility for p in result.pose_landmarks[0]]
                    if mode=='adaptive':
                        valid=vis[t]>.5
                        if valid.sum()>=15:
                            lo=np.min(xy[t,valid],axis=0);hi=np.max(xy[t,valid],axis=0)
                            candidate_center=(lo+hi)/2;candidate_side=np.clip(max(hi-lo)*1.5,.75*initial_side,2*initial_side)
                            if np.linalg.norm(candidate_center-center)<side*.3:
                                center=.85*center+.15*candidate_center;side=.9*side+.1*candidate_side
                times.append((time.perf_counter()-start)*1000)
        gt=np.stack([label['x'],label['y']],axis=-1).astype(float)-1
        np.savez_compressed(target,xy=xy,world=world,visibility=vis,gt=gt,visible=label['visibility'],bbox=np.asarray(label['bbox'],float),image_scale=max(h,w),processing_ms=times,rois=rois,initial_box=initial)
        print(split,mode,sid,'frames',n,'coverage',np.isfinite(xy[:,0,0]).mean(),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--split',choices=['development','validation','final_test'],default='validation');p.add_argument('--mode',choices=['full','static','adaptive'],required=True);p.add_argument('--ids',nargs='*');a=p.parse_args();run(a.split,a.mode,a.ids)
