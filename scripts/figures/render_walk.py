from pathlib import Path
import bpy
root=Path(__file__).resolve().parents[1]
scene=bpy.context.scene
scene.cycles.samples=16
scene.render.resolution_percentage=75
for frame in [1,40,80,120]:
 scene.frame_set(frame)
 scene.render.filepath=str(root/"paper/figures"/f"walk{frame}.png")
 bpy.ops.render.render(write_still=True)

