"""Measured replay-input to synchronized OpenGL swap-return latency."""
from pathlib import Path
import sys,json,time,collections
import numpy as np,cv2,mediapipe as mp,pygame
from OpenGL.GL import *
R=Path(__file__).resolve().parents[3];sys.path.insert(0,str(R/'src'))
from motion import source_rig,retarget,PARENT,MP
from refine import cgtr_stable
from contact_refine import detect_contacts,reconstruct
params=json.loads((R/'experiments/refinement/locked_method.json').read_text())['parameters']
pygame.init();screen=pygame.display.set_mode((800,600),pygame.OPENGL|pygame.DOUBLEBUF,vsync=1);pygame.display.set_caption('Pose animation latency measurement')
renderer=glGetString(GL_RENDERER).decode();glClearColor(.95,.97,.98,1);glMatrixMode(GL_PROJECTION);glLoadIdentity();glOrtho(-1.5,1.5,-1.3,1.3,-5,5);glMatrixMode(GL_MODELVIEW)
sid='1725';files=sorted((R/'data/Penn_Action/frames'/sid).glob('*.jpg'));hist=[];conf=[];starts=[];rows=[]
opt=mp.tasks.vision.PoseLandmarkerOptions(base_options=mp.tasks.BaseOptions(model_asset_path=str(R/'data/pose_landmarker_full.task')),running_mode=mp.tasks.vision.RunningMode.VIDEO)
with mp.tasks.vision.PoseLandmarker.create_from_options(opt) as detector:
 epoch=time.perf_counter()
 for t,file in enumerate(files[:120]):
  remaining=epoch+t/30-time.perf_counter()
  if remaining>0:time.sleep(remaining)
  start=time.perf_counter();starts.append(start);im=cv2.cvtColor(cv2.imread(str(file)),cv2.COLOR_BGR2RGB)
  pose=detector.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB,data=im),round(t*1000/30))
  p=np.full((33,3),np.nan);v=np.zeros(33)
  if pose.pose_landmarks:p=np.array([[q.x,q.y,q.z] for q in pose.pose_world_landmarks[0]]);v=np.array([q.visibility for q in pose.pose_landmarks[0]])
  hist.append(p);conf.append(v)
  if t<2:continue
  x=source_rig(np.array(hist));c=np.array(conf);rc=np.column_stack([np.minimum(c[:,23],c[:,24]),np.minimum(c[:,11],c[:,12]),np.minimum(c[:,7],c[:,8]),c[:,MP]])
  refined=cgtr_stable(x,rc,**params);rig,_=retarget(refined[:-2],True)
  contacts=detect_contacts(rig,leave=.4);world,_=reconstruct(rig,contacts,lock=True);q=world[-1]
  glClear(GL_COLOR_BUFFER_BIT|GL_DEPTH_BUFFER_BIT);glLoadIdentity();glLineWidth(8);glColor3f(.07,.48,.51);glBegin(GL_LINES)
  for j in range(1,15):
   for k in [PARENT[j],j]:glVertex3f(float(q[k,0]),float(q[k,2]),float(q[k,1]))
  glEnd();glFinish();before=time.perf_counter();pygame.display.flip();end=time.perf_counter();pygame.event.pump()
  if t>=12:rows.append({'frame':t-2,'latency_ms':(end-starts[t-2])*1000,'swap_ms':(end-before)*1000,'compute_display_ms':(end-start)*1000})
pygame.quit();out={'renderer':renderer,'nominal_fps':30,'endpoint':'replay frame processing start to OpenGL swap return; excludes capture and physical scanout','samples':rows,'latency_median_ms':float(np.median([r['latency_ms'] for r in rows])),'latency_p95_ms':float(np.percentile([r['latency_ms'] for r in rows],95))}
out['pipeline']='Full-history reference implementation: decode, inference, CGTR, retarget, hysteretic contact, leg IK, OpenGL draw and swap'
(R/'experiments/refinement/results/display_latency_contact.json').write_text(json.dumps(out,indent=2));print(out['renderer'],out['latency_median_ms'],out['latency_p95_ms'])
