"""El cubo de fábrica de Blender en Cycles con GPU. blender -b -P cubo.py -- <salida.png>"""
import bpy, sys
p = bpy.context.preferences.addons["cycles"].preferences
p.compute_device_type = "OPTIX"
p.get_devices()
for d in p.devices:
    d.use = True
s = bpy.context.scene
s.render.engine, s.cycles.device, s.cycles.samples = "CYCLES", "GPU", 32
s.render.resolution_x, s.render.resolution_y = 640, 360
s.render.filepath = sys.argv[sys.argv.index("--") + 1]
bpy.ops.render.render(write_still=True)
