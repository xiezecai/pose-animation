"""Short end-to-end integration clip; not part of reported study results."""
from pathlib import Path
import numpy as np,cv2,mediapipe as mp
from motion import source_rig,smooth,retarget
ROOT=Path(__file__).resolve().parents[1]
files=sorted((ROOT/'data/smoke/Penn_Action/frames/0001').glob('*.jpg'))[:40]
options=mp.tasks.vision.PoseLandmarkerOptions(base_options=mp.tasks.BaseOptions(model_asset_path=str(ROOT/'data/pose_landmarker_full.task')),running_mode=mp.tasks.vision.RunningMode.VIDEO)
world=np.full((len(files),33,3),np.nan)
with mp.tasks.vision.PoseLandmarker.create_from_options(options) as model:
    for i,f in enumerate(files):
        rgb=cv2.cvtColor(cv2.imread(str(f)),cv2.COLOR_BGR2RGB)
        result=model.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB,data=rgb),round(i*1000/30))
        if result.pose_world_landmarks:
            world[i]=[[p.x,p.y,p.z] for p in result.pose_world_landmarks[0]]
source=source_rig(world);filtered=smooth(source,'one_euro');positions,q=retarget(filtered,True)
np.savez_compressed(ROOT/'experiments/pilot/results/preflight_animation.npz',positions=positions,local_quaternions=q)
assert np.isfinite(positions).any()
print('End-to-end preflight:',len(files),'frames;',np.isfinite(positions[:,0,0]).sum(),'detected')
from figures import robot,plt
fig=plt.figure(figsize=(8,4));ax=fig.add_subplot(121)
ax.imshow(cv2.cvtColor(cv2.imread(str(files[20])),cv2.COLOR_BGR2RGB));ax.axis('off');ax.set_title('Integration input (not evaluation)')
robot(fig.add_subplot(122,projection='3d'),positions[20],'Hierarchical target character')
fig.tight_layout();fig.savefig(ROOT/'experiments/pilot/results/preflight.png',dpi=120)
