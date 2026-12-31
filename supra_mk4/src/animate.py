"""Assembly and turntable animation, rendered to numbered frames.

    python animate.py supra_mk4.blend outdir [first last [step]]

A file built with --kit gets its own sequence: engine in, hood shut, kit bolted
on, lights up, then the turn.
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

KIT_BUILD, KIT_TURN = 8.6, 5.6
KIT_STEPS = [                                    # anything not listed is there from the first frame
    (0.2, (0, 0, 1.3), r'^(Engine|Cylinder|Head gasket|Cam |Coil|Oil cap|Timing|Pulley|Drive belt|Alternator)'),
    (0.7, (0, 0, 1.3), r'^(Intake (plenum|runners)|Plenum|Runner|Injectors|Fuel rail|Throttle|Charge|Blow|Header|Compressor|Turbine|Turbo|Air filter|Hot side|Downpipe|Wastegate|Heat shield)'),
    (1.1, (0, 0, 1.3), r'^(Kit radiator|Radiator|Fan|Top radiator|Lower radiator|Strut brace|Battery|Fuse|Coolant|Oil catch|Breather|Wiring|Brake (booster|fluid|line)|Master)'),
    (1.5, (-1.2, 0, 0), r'^Intercooler'),
    (2.0, (-1.0, 0, .8), r'^Hood hinge'),
    (3.0, 'side', r'^Wide arch'),
    (3.3, 'side', r'^Arch (bolts|washers)'),
    (3.2, 'wheel', r'^(Wheel|Brake) (front|rear) [RL]$'),
    (4.0, 'side', r'^(Side skirt|Skirt|Canard|Fender louvres|Intake blade)'),
    (4.3, (-1.1, 0, 0), r'^(Front splitter|Splitter|Mouth (mesh|surround)|Duct (mesh|surround)|Tow strap)'),
    (4.7, (1.1, 0, 0), r'^(Diffuser|Titanium tip|Tip rim|Rear vent)'),
    (5.2, (.5, 0, 1.0), r'^(Ducktail|Roof fin)'),
    (5.5, (.5, 0, 1.2), r'^(Kit wing|Wing|End plate|Swan|Mount recess)'),
]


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


def lights_up(t0, t1):
    """Every glowing material fades in, with a short double flash first."""
    for m in bpy.data.materials:
        if not m.name.startswith('LED'):
            continue
        q = m.node_tree.nodes['Principled BSDF'].inputs['Emission Strength']
        full = q.default_value
        for t, k in ((t0, 0), (t0 + .10, .8), (t0 + .20, .05), (t0 + .35, .9), (t0 + .45, .2), (t1, 1)):
            q.default_value = full * k
            q.keyframe_insert('default_value', frame=1 + round(t * FPS))


def setup():
    s = bpy.context.scene
    kit = 'Hood hinge' in bpy.data.objects
    build, turn = (KIT_BUILD, KIT_TURN) if kit else (BUILD, TURN)
    total = int((build + turn) * FPS)
    s.render.fps, s.frame_start, s.frame_end = FPS, 1, total
    studio = {o.name for o in bpy.data.collections['Studio'].objects}
    left = []
    for o in list(bpy.data.objects):
        if o.name in studio or o.parent:
            continue
        for t0, off, pat in KIT_STEPS if kit else STEPS:
            if re.search(pat, o.name):
                break
        else:
            left.append(o.name)
            if kit:
                continue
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
        if o.name == 'Hood hinge':               # comes in open, then shuts
            for f, d in ((f0, 62), (f1 - 4, 62), (f1 + 14, 0)):
                o.rotation_euler = (0, math.radians(d), 0)
                o.keyframe_insert('rotation_euler', frame=f)
    print('in place from the start:' if kit else 'default step:', left)
    if kit:
        lights_up(6.9, 7.6)
    # camera orbit: slow drift while building, then one full turn
    cam = bpy.data.objects.new('Cam orbit', bpy.data.cameras.new('orbit'))
    bpy.data.collections['Studio'].objects.link(cam)
    cam.data.lens = 50
    s.camera = cam
    hero = math.radians(218)
    for f in range(1, total + 1):
        t = f / FPS
        if kit and t < build:
            # starts high over the engine bay, swings down and round to the front corner
            u = t / build
            e = u * u * (3 - 2 * u)
            q = min(max((t - 5.0) / 2.0, 0), 1) * min(max((8.4 - t) / 1.6, 0), 1)    # look at the wing go on
            q = q * q * (3 - 2 * q)
            a, r, h, z = hero - math.radians(26) * (1 - e) - math.radians(74) * q, 5.7 + 1.7 * min(1, u * 1.9), 3.3 - 2.1 * min(1, u * 1.7) ** .8 + .7 * q, .62
        elif t < build:
            u = t / build
            a, r, h, z = hero - math.radians(62) * (1 - u) ** 1.3, 7.9 - .5 * u, 2.35 - .95 * u, .62
        else:
            u = (t - build) / turn
            e = u * u * (3 - 2 * u)
            a, r, h, z = hero + 2 * math.pi * e, 7.4 - .35 * math.sin(math.pi * u), (1.20 if kit else 1.40) + .25 * math.sin(math.pi * u), .62
        cam.location = (1.33 + r * math.cos(a), r * math.sin(a), h)
        cam.rotation_euler = (Vector((1.33, 0, z)) - cam.location).to_track_quat('-Z', 'Y').to_euler('XYZ', cam.rotation_euler)
        cam.keyframe_insert('location', frame=f)
        cam.keyframe_insert('rotation_euler', frame=f)
    return total


if __name__ == '__main__':
    blend, out, *rng = sys.argv[1:]
    addon_utils.enable('cycles')
    bpy.ops.wm.open_mainfile(filepath=os.path.abspath(blend))
    total = setup()
    s = bpy.context.scene
    s.render.resolution_x, s.render.resolution_y = 960, 540
    s.render.resolution_percentage = 100
    s.cycles.samples = int(os.environ.get('SPP', 10))
    s.cycles.max_bounces = 5
    s.cycles.denoising_quality = 'FAST'
    s.cycles.adaptive_threshold = .06
    s.render.use_persistent_data = True
    s.render.threads_mode, s.render.threads = 'FIXED', int(os.environ.get('T', 2))
    s.render.image_settings.file_format = 'JPEG'
    s.render.image_settings.quality = 95
    a, b = (int(rng[0]), int(rng[1])) if rng else (1, total)
    for f in range(a, b + 1, int(rng[2]) if len(rng) > 2 else 1):
        fn = os.path.join(os.path.abspath(out), f'f{f:04d}.jpg')
        if os.path.exists(fn):
            continue
        s.frame_set(f)
        s.render.filepath = fn
        bpy.ops.render.render(write_still=True)
