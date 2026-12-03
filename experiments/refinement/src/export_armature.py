"""Export a genuine Blender Armature with rigid vertex-weight skinning.
Run: blender -b --python src/export_armature.py -- ANIMATION.npz
"""
import bpy,sys,json
from pathlib import Path
import numpy as np
from mathutils import Matrix,Vector,Quaternion
ROOT=Path(__file__).resolve().parents[1]
NAMES=['pelvis','chest','head','left_shoulder','left_elbow','left_wrist','right_shoulder','right_elbow','right_wrist','left_hip','left_knee','left_ankle','right_hip','right_knee','right_ankle']
PARENT=[-1,0,1,1,3,4,1,6,7,0,9,10,0,12,13]
LENGTH=[0,.48,.25,.20,.30,.26,.20,.30,.26,.13,.43,.43,.13,.43,.43]
path=Path(sys.argv[sys.argv.index('--')+1]);data=np.load(path);qs=data['local_quaternions'];positions=data['local_positions'];roots=data['root'];LENGTH=data['lengths'].tolist();ground_offset=float(data['ground_offset'])
bpy.ops.object.select_all(action='SELECT');bpy.ops.object.delete(use_global=False)
armdata=bpy.data.armatures.new('PoseDrivenSkeleton');arm=bpy.data.objects.new('PoseDrivenCharacter',armdata)
bpy.context.collection.objects.link(arm);bpy.context.view_layer.objects.active=arm;arm.select_set(True)
bpy.ops.object.mode_set(mode='EDIT');heads=[]
for j,name in enumerate(NAMES):
    head=Vector((0,0,0)) if j==0 else heads[PARENT[j]]+Vector((0,0,LENGTH[PARENT[j]]))
    heads.append(head);b=armdata.edit_bones.new(name);b.head=head;b.tail=head+Vector((0,0,LENGTH[j] if j else .08))
    if j:b.parent=armdata.edit_bones[NAMES[PARENT[j]]]
bpy.ops.object.mode_set(mode='OBJECT');arm.location.z=1;arm.show_in_front=True
def mat(name,c):
    m=bpy.data.materials.new(name);m.diffuse_color=(*c,1);m.use_nodes=True
    n=m.node_tree.nodes.get('Principled BSDF');n.inputs['Base Color'].default_value=(*c,1);n.inputs['Roughness'].default_value=.36
    return m
blue=mat('Blue ceramic',(.035,.31,.48));orange=mat('Orange ceramic',(.92,.34,.1));dark=mat('Dark joints',(.04,.055,.07))
def shell(j,location,scale,material,name):
    bpy.ops.mesh.primitive_uv_sphere_add(segments=24,ring_count=12,location=location)
    obj=bpy.context.object;obj.name=name;obj.scale=scale
    bpy.ops.object.transform_apply(location=True,rotation=True,scale=True)
    obj.parent=arm;obj.data.materials.append(material)
    group=obj.vertex_groups.new(name=NAMES[j]);group.add(list(range(len(obj.data.vertices))),1.,'REPLACE')
    mod=obj.modifiers.new('Rigid skeletal skinning','ARMATURE');mod.object=arm
    for face in obj.data.polygons:face.use_smooth=True
for j in range(1,15):
    radius=.075 if j in [4,7,10,13] else .055
    if j==1:radius=.16
    loc=heads[j]+Vector((0,0,LENGTH[j]/2));scale=(radius,radius,LENGTH[j]/2)
    if j==2:loc=heads[j]+Vector((0,0,.18));scale=(.12,.105,.15)
    shell(j,loc,scale,orange if 'right' in NAMES[j] else blue,NAMES[j]+'_shell')
    shell(j,heads[j],(.066,.066,.066),dark,NAMES[j]+'_joint')
rest=[armdata.bones[n].matrix_local.copy() for n in NAMES]
# A Blender bone's longitudinal axis is local Y; our export uses local Z.
axisfix=Matrix.Rotation(np.pi/2,4,'X')
for t,frame in enumerate(qs):
    arm.location=Vector(roots[t].tolist())+Vector((0,0,ground_offset));arm.keyframe_insert('location',frame=t+1)
    if not np.isfinite(frame).all():continue
    world=[Matrix.Identity(4) for _ in NAMES];desired=[rest[0]]
    for j in range(1,15):
        x,y,z,w=frame[j];world[j]=world[PARENT[j]]@Quaternion((w,x,y,z)).to_matrix().to_4x4()
        desired.append(Matrix.Translation(Vector(positions[t,PARENT[j]].tolist()))@world[j]@axisfix)
    for j in range(1,15):
        basis=rest[j].inverted()@rest[PARENT[j]]@desired[PARENT[j]].inverted()@desired[j]
        p=arm.pose.bones[NAMES[j]];p.rotation_mode='QUATERNION';p.matrix_basis=basis
        p.keyframe_insert('location',frame=t+1);p.keyframe_insert('rotation_quaternion',frame=t+1);p.keyframe_insert('scale',frame=t+1)
maxerr=0.
checked=0
for t in range(len(qs)):
    if not np.isfinite(qs[t]).all():continue
    bpy.context.scene.frame_set(int(t)+1);bpy.context.view_layer.update();checked+=1
    for j in range(1,15):
        endpoint=arm.matrix_world@arm.pose.bones[NAMES[j]].tail
        maxerr=max(maxerr,float(np.linalg.norm(np.array(endpoint)-positions[t,j]-roots[t]-[0,0,ground_offset])))
assert maxerr<1e-5,maxerr
(ROOT/'results/armature_validation.json').write_text(json.dumps({'source':str(path),'max_endpoint_error_m':maxerr,'frames_checked':checked,'bone_count':len(NAMES),'rigid_weighted_meshes':28},indent=2))
floor=mat('Floor',(.72,.77,.80));bpy.ops.mesh.primitive_plane_add(size=200,location=(0,0,-.02));bpy.context.object.data.materials.append(floor)
def aim(o):o.rotation_euler=(Vector((0,0,1))-o.location).to_track_quat('-Z','Y').to_euler()
bpy.ops.object.camera_add(location=(3.2,-5.2,2.5));camera=bpy.context.object;aim(camera);camera.data.type='ORTHO';camera.data.ortho_scale=2.8
scene=bpy.context.scene;scene.camera=camera
for loc,power in [((2,-3,5),900),((-3,-1,3),600)]:
    bpy.ops.object.light_add(type='AREA',location=loc);light=bpy.context.object;light.data.energy=power;light.data.size=5;aim(light)
scene.render.engine='CYCLES';scene.cycles.samples=48;scene.cycles.use_denoising=False
scene.render.resolution_x=640;scene.render.resolution_y=640;scene.render.resolution_percentage=100
scene.render.fps=30;scene.frame_start=1;scene.frame_end=len(qs);scene.world.color=(.25,.25,.25)
scene.frame_set(max(1,len(qs)//2));bpy.context.view_layer.objects.active=arm
bpy.ops.wm.save_as_mainfile(filepath=str(ROOT/'output/rigged_character.blend'))
scene.render.image_settings.file_format='PNG';scene.render.filepath=str(ROOT/'output/rigged_character.png');bpy.ops.render.render(write_still=True)
print('ARMATURE VERIFIED',maxerr,'metres')
