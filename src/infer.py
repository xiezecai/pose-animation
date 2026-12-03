"""Cache MediaPipe estimates and actual CPU inference timings per frame."""
from pathlib import Path
import json,time,platform,hashlib
import numpy as np
import cv2,mediapipe as mp
from scipy.io import loadmat
ROOT=Path(__file__).resolve().parents[1]
def run():
    out=ROOT/'experiments/pilot/results/cache';out.mkdir(exist_ok=True)
    manifest=json.loads((ROOT/'data/manifest.json').read_text())
    model=ROOT/'data/pose_landmarker_full.task'
    options=mp.tasks.vision.PoseLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(model)),
        running_mode=mp.tasks.vision.RunningMode.VIDEO,num_poses=1,
        min_pose_detection_confidence=.5,min_pose_presence_confidence=.5,min_tracking_confidence=.5)
    for record in manifest:
        sid=record['id']; target=out/f'{sid}.npz'
        if target.exists():continue
        folder=ROOT/'data/Penn_Action/frames'/sid
        files=sorted(folder.glob('*.jpg'))
        label=loadmat(ROOT/'data/Penn_Action/labels'/f'{sid}.mat',squeeze_me=True)
        assert len(files)==record['nframes'],(sid,len(files),record)
        xy=np.full((len(files),33,2),np.nan);world=np.full((len(files),33,3),np.nan)
        visibility=np.zeros((len(files),33));times=[];decode=[]
        with mp.tasks.vision.PoseLandmarker.create_from_options(options) as detector:
            for i,f in enumerate(files):
                start=time.perf_counter();rgb=cv2.cvtColor(cv2.imread(str(f)),cv2.COLOR_BGR2RGB)
                image=mp.Image(image_format=mp.ImageFormat.SRGB,data=rgb)
                decode.append((time.perf_counter()-start)*1000)
                start=time.perf_counter();r=detector.detect_for_video(image,round(i*1000/30))
                times.append((time.perf_counter()-start)*1000)
                if r.pose_landmarks:
                    xy[i]=[[p.x*rgb.shape[1],p.y*rgb.shape[0]] for p in r.pose_landmarks[0]]
                    world[i]=[[p.x,p.y,p.z] for p in r.pose_world_landmarks[0]]
                    visibility[i]=[p.visibility for p in r.pose_landmarks[0]]
        # MATLAB coordinates are 1-based; OpenCV pixel centers are 0-based.
        gt=np.stack([label['x'],label['y']],axis=-1)-1
        np.savez_compressed(target,xy=xy,world=world,visibility=visibility,gt=gt,
            visible=label['visibility'],bbox=label['bbox'],image_scale=max(rgb.shape[:2]),inference_ms=times,decode_ms=decode)
        print(sid,record['action'],len(files),'coverage',np.isfinite(xy[:,0,0]).mean(),flush=True)
    environment=dict(python=platform.python_version(),platform=platform.platform(),mediapipe=mp.__version__,
        opencv=cv2.__version__,numpy=np.__version__,model_sha256=hashlib.sha256(model.read_bytes()).hexdigest(),
        assumed_fps=30,inference_device='CPU',note='Sequence images lack source timestamps; 30 Hz is a processing convention, not measured capture FPS.')
    (ROOT/'experiments/pilot/results/environment.json').write_text(json.dumps(environment,indent=2))
if __name__=='__main__':run()
