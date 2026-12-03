"""Cache up to four full-image pose hypotheses; no annotation-based crop."""
from pathlib import Path
import json,time,argparse
import numpy as np,cv2,mediapipe as mp
from scipy.io import loadmat
ROOT=Path(__file__).resolve().parents[3];BASELINES=ROOT/'experiments/baselines'
p=argparse.ArgumentParser();p.add_argument('--split',default='validation');a=p.parse_args()
if a.split=='final_test' and not (BASELINES/'locked_method.json').exists():raise RuntimeError('Final test locked')
records=[r for r in json.loads((BASELINES/'splits.json').read_text()) if r['split']==a.split]
out=BASELINES/'results/candidates';out.mkdir(exist_ok=True)
opts=mp.tasks.vision.PoseLandmarkerOptions(base_options=mp.tasks.BaseOptions(model_asset_path=str(ROOT/'data/pose_landmarker_full.task')),running_mode=mp.tasks.vision.RunningMode.VIDEO,num_poses=4,min_pose_detection_confidence=.5,min_pose_presence_confidence=.5,min_tracking_confidence=.5)
for r in records:
    sid=r['id'];target=out/f'{sid}.npz'
    if target.exists():continue
    files=sorted((ROOT/'data/Penn_Action/frames'/sid).glob('*.jpg'));n=len(files)
    xy=np.full((n,4,33,2),np.nan);world=np.full((n,4,33,3),np.nan);vis=np.zeros((n,4,33));times=[]
    with mp.tasks.vision.PoseLandmarker.create_from_options(opts) as model:
        for t,f in enumerate(files):
            start=time.perf_counter();rgb=cv2.cvtColor(cv2.imread(str(f)),cv2.COLOR_BGR2RGB);h,w=rgb.shape[:2]
            result=model.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB,data=rgb),round(t*1000/30))
            for k,pose in enumerate(result.pose_landmarks):
                xy[t,k]=[[v.x*w,v.y*h] for v in pose];world[t,k]=[[v.x,v.y,v.z] for v in result.pose_world_landmarks[k]];vis[t,k]=[v.visibility for v in pose]
            times.append((time.perf_counter()-start)*1000)
    m=loadmat(ROOT/'data/Penn_Action/labels'/f'{sid}.mat',squeeze_me=True)
    np.savez_compressed(target,xy=xy,world=world,visibility=vis,processing_ms=times,image_scale=max(h,w),
        gt=np.stack([m['x'],m['y']],axis=-1).astype(float)-1,visible=m['visibility'],bbox=np.asarray(m['bbox'],float),initial_box=np.asarray(m['bbox'][0],float)-1)
    print('candidates',sid,n,flush=True)
