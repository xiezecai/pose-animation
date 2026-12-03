"""Integration preflight on an official RGB frame, separate from evaluation."""
from pathlib import Path
import json,time
import cv2,mediapipe as mp
ROOT=Path(__file__).resolve().parents[1]
f=ROOT/'data/smoke/Penn_Action/frames/0001/000001.jpg'
rgb=cv2.cvtColor(cv2.imread(str(f)),cv2.COLOR_BGR2RGB)
options=mp.tasks.vision.PoseLandmarkerOptions(base_options=mp.tasks.BaseOptions(
    model_asset_path=str(ROOT/'data/pose_landmarker_full.task')))
start=time.perf_counter()
with mp.tasks.vision.PoseLandmarker.create_from_options(options) as model:
    result=model.detect(mp.Image(image_format=mp.ImageFormat.SRGB,data=rgb))
record={'mediapipe':mp.__version__,'image_shape':list(rgb.shape),
    'detected_people':len(result.pose_landmarks),'elapsed_seconds_including_model_load':time.perf_counter()-start,
    'note':'Integration preflight only; not included in paper metrics.'}
assert record['detected_people']>0,record
(ROOT/'experiments/pilot/results/smoke.json').write_text(json.dumps(record,indent=2))
print(record)
