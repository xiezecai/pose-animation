"""Full-image pose estimates for a predefined small MPI-INF-3DHP subset."""
from pathlib import Path
import json,argparse,time
import cv2,h5py,numpy as np,mediapipe as mp
R=Path(__file__).resolve().parents[3]
def run(split):
    records=[dict(json.loads((R/'experiments/refinement/walking_development.json').read_text()),split='development')]
    if split=='final_test':assert (R/'experiments/refinement/locked_method.json').exists()
    out=R/'experiments/refinement/results/mpi3dhp';out.mkdir(exist_ok=True)
    for r in records:
        sid=r['subject'];target=out/f'{sid}_walking.npz'
        if target.exists():continue
        ids=np.array(r['frames']);n=len(ids);world=np.full((n,33,3),np.nan);xy=np.full((n,33,2),np.nan);confidence=np.zeros((n,33));timings=[]
        options=mp.tasks.vision.PoseLandmarkerOptions(base_options=mp.tasks.BaseOptions(model_asset_path=str(R/'data/pose_landmarker_full.task')),running_mode=mp.tasks.vision.RunningMode.VIDEO,num_poses=1)
        with mp.tasks.vision.PoseLandmarker.create_from_options(options) as detector:
            for t,fid in enumerate(ids):
                path=R/'data/mpi3dhp_subset'/sid/'imageSequence'/f'img_{fid:06d}.jpg'
                if not path.exists():raise FileNotFoundError(path)
                start=time.perf_counter();im=cv2.cvtColor(cv2.imread(str(path)),cv2.COLOR_BGR2RGB);h,w=im.shape[:2]
                pose=detector.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB,data=im),round(t*1000/30))
                if pose.pose_landmarks:
                    xy[t]=[[p.x*w,p.y*h] for p in pose.pose_landmarks[0]];confidence[t]=[p.visibility for p in pose.pose_landmarks[0]]
                    world[t]=[[p.x,p.y,p.z] for p in pose.pose_world_landmarks[0]]
                timings.append((time.perf_counter()-start)*1000)
        with h5py.File(R/'data/mpi3dhp_subset'/sid/'annot_data.mat') as f:
            gt3=f['annot3'][:][ids-1,0];gt2=f['annot2'][:][ids-1,0];valid=f['valid_frame'][:].reshape(-1)[ids-1]
        np.savez_compressed(target,xy=xy,world=world,visibility=confidence,gt3=gt3,gt2=gt2,valid=valid,frames=ids,processing_ms=timings)
        print(sid,'frames',n,'official valid',int(valid.sum()),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--split',default='development');run(p.parse_args().split)
