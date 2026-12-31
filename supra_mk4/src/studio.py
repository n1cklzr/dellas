"""Studio floor, lights and cameras."""
import math
import bpy
from mathutils import Vector

CAMS = {  # location, target, lens
    'hero_front': ((-5.05, -4.15, 1.05), (.98, .02, .56), 58),
    'hero_rear': ((7.75, -4.30, 1.45), (1.62, .02, .60), 60),
    'side': ((1.33, -11.5, .85), (1.33, 0, .60), 80),
    'front': ((-9.2, 0, .82), (0, 0, .60), 120),
    'rear': ((11.8, 0, .95), (3, 0, .62), 118),
    'top': ((1.33, -.001, 13), (1.33, 0, 0), 88),
    'front_detail': ((-2.75, -1.95, .95), (-.52, -.45, .53), 62),
    'rear_detail': ((5.55, -1.75, 1.15), (3.30, -.25, .72), 62),
    'engine': ((-2.05, -1.25, 1.95), (.02, .02, .62), 42),
    'kit_front': ((-4.60, -4.10, .82), (.92, .02, .52), 52),
    'kit_rear': ((7.40, -4.35, 1.30), (1.72, .02, .66), 54),
    'kit_side': ((1.42, -11.5, .85), (1.42, 0, .66), 76),
    'kit_tail': ((11.8, 0, .98), (3, 0, .70), 104),
    'kit_cabin': ((2.30, .02, 1.06), (1.05, -.08, .72), 19),
    'wing': ((5.05, -2.30, 1.72), (3.30, -.05, .98), 52),
    'wheel': ((-1.15, -3.1, .55), (.05, -.80, .36), 85),
    'cabin': ((2.02, .02, 1.12), (.95, -.16, .70), 20),
    'cockpit': ((1.60, -.365, 1.07), (1.02, -.33, .78), 24),
}


def aim(o, target):
    o.rotation_euler = (Vector(target) - o.location).to_track_quat('-Z', 'Y').to_euler()


def camera(name, coll):
    loc, tgt, lens = CAMS[name]
    c = bpy.data.cameras.new(name)
    o = bpy.data.objects.new('Cam ' + name, c)
    coll.objects.link(o)
    o.location, c.lens = loc, lens
    aim(o, tgt)
    if name == 'top':
        o.rotation_euler = (0, 0, 0)
    c.clip_start = .02
    return o


def area(name, coll, loc, target, size, energy, color=(1, 1, 1)):
    l = bpy.data.lights.new(name, 'AREA')
    l.shape, l.size, l.size_y, l.energy, l.color = 'RECTANGLE', size[0], size[1], energy, color
    o = bpy.data.objects.new(name, l)
    coll.objects.link(o)
    o.location = loc
    aim(o, target)
    return o


def build(coll, kit=False, floor=(.20, .20, .205), world=(.055, .057, .062)):
    # floor sweeping up into a backdrop on every side
    n, V, F = 96, [], []
    prof = [(0, 0), (9.0, 0), (10.5, .10), (12.0, .50), (13.2, 1.2), (14.0, 2.3), (14.4, 4), (14.5, 9)]
    for i in range(n):
        a = i * 2 * math.pi / n
        V += [(1.33 + r * math.cos(a), r * math.sin(a), z) for r, z in prof]
    k = len(prof)
    for i in range(n):
        j = (i + 1) % n
        F += [(i * k + a, j * k + a, j * k + a + 1, i * k + a + 1) for a in range(k - 1)]
    me = bpy.data.meshes.new('Studio')
    me.from_pydata(V, [], F)
    me.shade_smooth()
    o = bpy.data.objects.new('Studio floor', me)
    coll.objects.link(o)
    m = bpy.data.materials.new('Studio grey')
    b = m.node_tree.nodes['Principled BSDF']
    b.inputs['Base Color'].default_value = (*floor, 1)
    b.inputs['Roughness'].default_value = .30
    b.inputs['Specular IOR Level'].default_value = .35
    me.materials.append(m)
    w = bpy.data.worlds.new('Studio')
    bpy.context.scene.world = w
    bg = w.node_tree.nodes['Background']
    bg.inputs[0].default_value = (*world, 1)
    bg.inputs[1].default_value = 1
    # one long overhead softbox draws the shoulder line; two strips rake the sides
    area('Overhead softbox', coll, (1.2, 0, 4.6), (1.2, 0, 0), (6.2, 1.9), 430)
    area('Left strip', coll, (.2, -6.2, 2.7), (1.2, 0, .55), (7.0, .8), 330)
    area('Right strip', coll, (.8, 6.4, 2.4), (1.2, 0, .6), (7.0, .8), 230)
    area('Nose fill', coll, (-7.6, -1.4, 2.8), (-.4, 0, .5), (4.4, 1.9), 210)
    cabin_light(coll, kit)
    area('Tail fill', coll, (9.4, 1.4, 2.5), (3.2, 0, .6), (3.2, 1.1), 170)


def cabin_light(coll, kit=False):
    """Soft fill inside the cabin; barely visible from outside."""
    o = area('Cabin fill', coll, (1.72, 0, 1.17), (1.45, 0, .5), (.75, .34), 18.0 if kit else 10.0, (1, .985, .96))
    o.visible_camera = False
    o.visible_glossy = False
    return o


def cycles(samples=96, w=1600, h=900, threads=0):
    s = bpy.context.scene
    s.render.engine = 'CYCLES'
    s.cycles.device = 'CPU'
    s.cycles.samples = samples
    s.cycles.use_adaptive_sampling = True
    s.cycles.adaptive_threshold = .02
    s.cycles.max_bounces = 10
    s.cycles.transparent_max_bounces = 16
    s.cycles.caustics_reflective = s.cycles.caustics_refractive = False
    s.cycles.sample_clamp_indirect = 6
    s.cycles.use_denoising = True
    s.cycles.denoiser = 'OPENIMAGEDENOISE'
    s.render.resolution_x, s.render.resolution_y, s.render.resolution_percentage = w, h, 100
    s.view_settings.view_transform = 'AgX'
    s.view_settings.look = 'AgX - Medium High Contrast'
    if threads:
        s.render.threads_mode, s.render.threads = 'FIXED', threads
