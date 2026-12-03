"""Blender background script: create an animated hierarchical rigid-part character.
Usage: blender -b --python src/export_blender.py -- results/animations/ID_constrained.npz
"""
import bpy,sys,json,math
from pathlib import Path
from mathutils import Quaternion,Vector
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
# Do not import scipy-dependent motion module in Blender's Python.
NAMES=['pelvis','chest','head','left_shoulder','left_elbow','left_wrist','right_shoulder','right_elbow','right_wrist','left_hip','left_knee','left_ankle','right_hip','right_knee','right_ankle']
PARENT=[-1,0,1,1,3,4,1,6,7,0,9,10,0,12,13]
LENGTH=[0,.48,.25,.20,.30,.26,.20,.30,.26,.13,.43,.43,.13,.43,.43]
source=Path(sys.argv[sys.argv.index('--')+1]);data=np.load(source)
qs=data['local_quaternions'];positions=data['positions']
bpy.ops.object.select_all(action='SELECT');bpy.ops.object.delete(use_global=False)
def material(name,color,metal=.0):
    m=bpy.data.materials.new(name);m.diffuse_color=(*color,1);m.use_nodes=True
    bs=m.node_tree.nodes.get('Principled BSDF');bs.inputs['Base Color'].default_value=(*color,1)
    bs.inputs['Metallic'].default_value=metal;bs.inputs['Roughness'].default_value=.35
    return m
blue=material('ceramic blue',(.045,.30,.52),.25)
orange=material('warm accent',(.95,.36,.10),.2)
dark=material('joint rubber',(.035,.05,.07))
ground=material('floor',(.75,.80,.84))
nodes=[]
for j,name in enumerate(NAMES):
    node=bpy.data.objects.new(name,None);bpy.context.collection.objects.link(node)
    node.rotation_mode='QUATERNION'
    if j:
        node.parent=nodes[PARENT[j]]
        node.location=(0,0,LENGTH[PARENT[j]])
    else:node.location=(0,0,1.0)
    nodes.append(node)
    if not j:continue
    radius=.07 if j in [4,7,10,13] else .055
    if j==1: radius=.16
    bpy.ops.mesh.primitive_uv_sphere_add(segments=16,ring_count=8)
    obj=bpy.context.object;obj.name=name+'_shell';obj.parent=node
    obj.location=(0,0,LENGTH[j]/2);obj.scale=(radius,radius,LENGTH[j]/2)
    obj.data.materials.append(orange if 'right' in name else blue)
    for poly in obj.data.polygons:poly.use_smooth=True
    bpy.ops.mesh.primitive_uv_sphere_add(segments=12,ring_count=8,radius=.065)
    joint=bpy.context.object;joint.name=name+'_joint';joint.parent=node;joint.location=(0,0,0)
    joint.data.materials.append(dark)
    if j==2:
        obj.scale=(.12,.105,.15);obj.location=(0,0,.17)
for t,frame in enumerate(qs):
    if not np.isfinite(frame).all():continue
    for j in range(1,15):
        x,y,z,w=frame[j];nodes[j].rotation_quaternion=Quaternion((w,x,y,z))
        nodes[j].keyframe_insert('rotation_quaternion',frame=t+1)
# Verify Blender hierarchy endpoints against the independent numerical animation.
maxerr=0.
for t in np.linspace(0,len(qs)-1,min(12,len(qs)),dtype=int):
    if not np.isfinite(qs[t]).all():continue
    bpy.context.scene.frame_set(int(t)+1);bpy.context.view_layer.update()
    for j in range(1,15):
        endpoint=nodes[j].matrix_world@Vector((0,0,LENGTH[j]))
        maxerr=max(maxerr,float(np.linalg.norm(np.array(endpoint)-positions[t,j]-[0,0,1])))
assert maxerr<1e-5,maxerr
(ROOT/'experiments/pilot/results/blender_validation.json').write_text(json.dumps({'max_endpoint_error_m':maxerr,'frames_checked':min(12,len(qs))},indent=2))
bpy.ops.mesh.primitive_plane_add(size=200,location=(0,0,-.02));bpy.context.object.data.materials.append(ground)
def aim(obj,point):obj.rotation_euler=(Vector(point)-obj.location).to_track_quat('-Z','Y').to_euler()
bpy.ops.object.camera_add(location=(3.2,-5.2,2.5));camera=bpy.context.object;aim(camera,(0,0,1));camera.data.type='ORTHO';camera.data.ortho_scale=2.8
scene=bpy.context.scene;scene.camera=camera
for loc,power,size in [((2,-3,5),900,5),((-3,-1,3),600,4)]:
    bpy.ops.object.light_add(type='AREA',location=loc);lamp=bpy.context.object;lamp.data.energy=power;lamp.data.shape='DISK';lamp.data.size=size;aim(lamp,(0,0,1))
scene.render.engine='CYCLES';scene.cycles.samples=16;scene.cycles.use_denoising=False
scene.render.resolution_x=640;scene.render.resolution_y=640;scene.render.resolution_percentage=100
scene.render.fps=30;scene.frame_start=1;scene.frame_end=len(qs)
scene.world.color=(.25,.25,.25)
scene.frame_set(max(1,len(qs)//2))
bpy.ops.wm.save_as_mainfile(filepath=str(ROOT/'output/animated_character.blend'))
scene.render.image_settings.file_format='PNG';scene.render.filepath=str(ROOT/'output/character_preview.png')
bpy.ops.render.render(write_still=True)
print('SAVED animated hierarchy; maximum endpoint error',maxerr)
