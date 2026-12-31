"""Assembly and turntable animation, rendered to numbered frames.

    python animate.py supra_mk4.blend outdir [first last [step]]
"""
import math
import os
import re
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bpy
import addon_utils
from mathutils import Vector

FPS, BUILD, TURN = 20, 9.4, 6.6
TOTAL = int((BUILD + TURN) * FPS)

# (start second, travel offset, name pattern); first match wins
STEPS = [
    (0.0, (0, 0, .9), r'Floor pan|Exhaust|Resonator|Silencer|Propeller|Differential|Suspension|Spring'),
    (0.7, 'wheel', r'^(Wheel|Brake) (front|rear) [RL]$'),
    (1.7, (0, 0, 1.5), r'^(Carpet|Dashboard|Vent|Stack|Radio|Knob|Dial|Gauge|Needle|Temp|Steering|Horn|Column|Gear|Handbrake|Pedal)'),
    (2.4, (0, 0, 1.5), r'^(Driver seat|Passenger seat|Rear bench)'),
    (3.1, (0, 0, 1.6), r'^(Inner shell|Body shell|Headliner|Sun visor|Interior mirror|Quarter|Wheel well|Fuel|Antenna|Side intake|Cowl)(?! glass [RL])'),
    (4.0, 'side', r'^(Belt|Door( [RL]|( card| top| pull| lock| lock slot| handle [RL]))?(\.|$)|Inner handle|Speaker|Front fender)'),
    (4.7, (-1.3, 0, 0), r'^(Front bumper|Bumper|Radiator|Mouth|Side duct|Marker front)'),
    (4.9, (1.3, 0, 0), r'^(Rear bumper|Plate|Number|Marker rear)'),
    (5.5, (-.5, 0, 1.0), r'^(Hood|Washer)'),
    (5.7, (.5, 0, 1.0), r'^(Hatch)'),
    (6.2, (0, 0, .9), r'(glass|Glass|seal|pillar|frit)'),
    (6.8, (-.8, 0, 0), r'^(Headlight|Fog|Foglight|Front indicator)'),
    (7.0, (.8, 0, 0), r'^(Tail|Taillight)'),
    (7.5, 'side', r'^(Door mirror|Mirror)'),
    (7.6, (0, 0, .6), r'^(Wiper|Rear wiper)'),
    (7.9, (.7, 0, .5), r'^(Rear wing|Wing)'),
]
MOVE = 1.05


def ease(o, path, f0, f1):
    act = o.animation_data.action
    try:
        curves = act.fcurves
    except AttributeError:                       # layered actions
        from bpy_extras import anim_utils
        curves = anim_utils.action_get_channelbag_for_slot(act, o.animation_data.action_slot).fcurves
    for c in curves:
        if c.data_path == path:
            for k in c.keyframe_points:
                k.interpolation, k.easing = 'CUBIC', 'EASE_OUT'


def setup():
    s = bpy.context.scene
    s.render.fps, s.frame_start, s.frame_end = FPS, 1, TOTAL
    studio = {o.name for o in bpy.data.collections['Studio'].objects}
    left = []
    for o in list(bpy.data.objects):
        if o.name in studio or o.parent:
            continue
        for t0, off, pat in STEPS:
            if re.search(pat, o.name):
                break
        else:
            left.append(o.name)
            t0, off = 3.1, (0, 0, 1.6)
        f0, f1 = 1 + round(t0 * FPS), 1 + round((t0 + MOVE) * FPS)
        end = o.location.copy()
        if off in ('wheel', 'side'):
            c = sum((o.matrix_world @ Vector(b) for b in o.bound_box), Vector()) / 8 if o.type != 'EMPTY' else o.location
            delta = Vector((0, math.copysign(1.35 if off == 'wheel' else 1.1, c.y), 0))
        else:
            delta = Vector(off)
        o.location = end + delta
        o.keyframe_insert('location', frame=f0)
        o.location = end
        o.keyframe_insert('location', frame=f1)
        ease(o, 'location', f0, f1)
        for k in [o] + list(o.children):
            k.hide_render = True
            k.keyframe_insert('hide_render', frame=0)
            k.keyframe_insert('hide_render', frame=f0 - 1)
            k.hide_render = False
            k.keyframe_insert('hide_render', frame=f0)
        if off == 'wheel' and o.name.startswith('Wheel'):
            r = o.rotation_euler.y
            o.rotation_euler.y = r + 3.2
            o.keyframe_insert('rotation_euler', frame=f0)
            o.rotation_euler.y = r
            o.keyframe_insert('rotation_euler', frame=f1 + 6)
            ease(o, 'rotation_euler', f0, f1)
    print('default step:', left)
    # camera orbit: slow drift while building, then one full turn
    cam = bpy.data.objects.new('Cam orbit', bpy.data.cameras.new('orbit'))
    bpy.data.collections['Studio'].objects.link(cam)
    cam.data.lens = 50
    s.camera = cam
    hero = math.radians(218)
    for f in range(1, TOTAL + 1):
        t = f / FPS
        if t < BUILD:
            u = t / BUILD
            a, r, h, z = hero - math.radians(62) * (1 - u) ** 1.3, 7.9 - .5 * u, 2.35 - .95 * u, .62
        else:
            u = (t - BUILD) / TURN
            e = u * u * (3 - 2 * u)
            a, r, h, z = hero + 2 * math.pi * e, 7.4 - .35 * math.sin(math.pi * u), 1.40 + .25 * math.sin(math.pi * u), .62
        cam.location = (1.33 + r * math.cos(a), r * math.sin(a), h)
        cam.rotation_euler = (Vector((1.33, 0, z)) - cam.location).to_track_quat('-Z', 'Y').to_euler('XYZ', cam.rotation_euler)
        cam.keyframe_insert('location', frame=f)
        cam.keyframe_insert('rotation_euler', frame=f)


if __name__ == '__main__':
    blend, out, *rng = sys.argv[1:]
    addon_utils.enable('cycles')
    bpy.ops.wm.open_mainfile(filepath=os.path.abspath(blend))
    setup()
    s = bpy.context.scene
    s.render.resolution_x, s.render.resolution_y = 960, 540
    s.render.resolution_percentage = 100
    s.cycles.samples = int(os.environ.get('SPP', 10))
    s.cycles.max_bounces = 5
    s.cycles.adaptive_threshold = .06
    s.render.use_persistent_data = True
    s.render.threads_mode, s.render.threads = 'FIXED', int(os.environ.get('T', 2))
    s.render.image_settings.file_format = 'JPEG'
    s.render.image_settings.quality = 95
    a, b = (int(rng[0]), int(rng[1])) if rng else (1, TOTAL)
    for f in range(a, b + 1, int(rng[2]) if len(rng) > 2 else 1):
        fn = os.path.join(os.path.abspath(out), f'f{f:04d}.jpg')
        if os.path.exists(fn):
            continue
        s.frame_set(f)
        s.render.filepath = fn
        bpy.ops.render.render(write_still=True)
