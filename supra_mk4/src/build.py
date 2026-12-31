"""Build the whole car and save supra_mk4.blend

Add --kit for the wide-body version with the engine bay and opening hood.

    python build.py [out.blend] [--res 0.008]      (needs `pip install bpy scikit-image`)
or  blender -b -P build.py -- out.blend
"""
import os
import sys
import time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bpy
import addon_utils
import numpy as np
from mathutils import Matrix
import spec
import body
import details
import materials
import studio
import surface
import wheels
from geo import piece_obj
from panels import flip

COLLS = ('Body', 'Glass', 'Lights', 'Trim', 'Wheels', 'Interior', 'Underbody', 'Studio')
IN_COLL = {'glass': 'Glass', 'glass_tint': 'Glass', 'frit': 'Glass', 'rubber': 'Trim', 'black_gloss': 'Trim',
           'black_plastic': 'Trim', 'lens': 'Lights', 'amber': 'Lights', 'red_lens': 'Lights', 'void': 'Underbody'}


def unmirrored(me):
    """Copy of a lettering mesh that still reads correctly on the mirrored side."""
    me = me.copy()
    v = np.empty(len(me.vertices) * 3)
    me.vertices.foreach_get('co', v)
    v[0::3] *= -1
    me.vertices.foreach_set('co', v)
    me.flip_normals()
    me.update()
    return me


def tuck_inside(coll, margin=.014):
    """Pull any cabin vertex that reaches the bodywork back under the skin."""
    moved = {}
    for o in coll.objects:
        if o.type != 'MESH':
            continue
        me, W = o.data, np.array(o.matrix_world)
        v = np.empty(len(me.vertices) * 3)
        me.vertices.foreach_get('co', v)
        p = v.reshape(-1, 3) @ W[:3, :3].T + W[:3, 3]
        total = 0
        for _ in range(4):
            bad = (surface.F(*p.T) > -margin) & (p[:, 2] > .30)
            if not bad.any():
                break
            total = max(total, int(bad.sum()))
            q = p[bad]
            p[bad] = q - surface.normal(q) * (surface.F(*q.T) + margin + .001)[:, None]
        if total:
            moved[o.name] = total
            me.vertices.foreach_set('co', ((p - W[:3, 3]) @ np.linalg.inv(W[:3, :3]).T).ravel())
            me.update()
    print('tucked under the skin:', moved)


def hood_hinge(C, extra):
    """Parent everything on the hood to an empty at the cowl, so it opens."""
    h = bpy.data.objects.new('Hood hinge', None)
    h.empty_display_size = .15
    h.location = (.470, 0, .885)
    C['Body'].objects.link(h)
    bpy.context.view_layer.update()
    for o in [bpy.data.objects['Hood'], bpy.data.objects['Hood inner']] + extra:
        o.parent = h
        o.matrix_parent_inverse = h.matrix_world.inverted()
    return h


def car(res=.008, interior=True, kit=False):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    addon_utils.enable('cycles')
    sc = bpy.context.scene
    sc.unit_settings.system = 'METRIC'
    C = {}
    for n in COLLS:
        C[n] = bpy.data.collections.new(n)
        sc.collection.children.link(C[n])
    M = materials.make()
    if kit:
        M.update(materials.kit())
        C['Engine'] = bpy.data.collections.new('Engine')
        sc.collection.children.link(C['Engine'])
    P = body.build(res, log=lambda *a: None, kit=kit)
    for n, (pc, mat, kind) in P.items():
        if kind == 'raw':
            continue
        c = C[IN_COLL.get(mat, 'Body')]
        nice = n.replace('_', ' ').capitalize()
        if kind == 'side':
            piece_obj(nice + ' R', pc, M[mat], c)
            piece_obj(nice + ' L', flip(pc), M[mat], c)
        else:
            piece_obj(nice, pc, M[mat], c)
    hood_parts = []
    if kit:
        import kit as K
        import kit_cabin
        import kit_wheels
        import engine
        hood_parts = K.build(P, M, C)
        engine.build(M, C['Engine'])
    else:
        details.build(P, M, C)
    # wheels: build one front and one rear, share the mesh data across the axle
    for tag, x, track, sp, rw, dr, big in (('front', 0, spec.TRACK_F, spec.TYRE_F, 8 * .0254, .1615, True),
                                           ('rear', spec.WHEELBASE, spec.TRACK_R, spec.TYRE_R, 9.5 * .0254, .1620, False)):
        if kit:
            sp = kit_wheels.FRONT if big else kit_wheels.REAR
            track = sp['y'] * 2
            spin, fixed = kit_wheels.make(tag + ' R', sp, M, C['Wheels'], big)
        else:
            spin, fixed = wheels.make(tag + ' R', sp, rw, M, C['Wheels'], dr, big)
        z = sp['od'] / 2
        for e, side in ((spin, 1), (fixed, 1)):
            e.location = (x, track / 2, z)
        for e in (spin, fixed):
            L = bpy.data.objects.new(e.name.replace(' R', ' L'), None)
            L.empty_display_size = .1
            C['Wheels'].objects.link(L)
            L.location = (x, -track / 2, z)
            L.scale = (1, -1, 1)
            for ch in list(e.children):
                data = unmirrored(ch.data) if ch.name.startswith('Sidewall') else ch.data
                k = bpy.data.objects.new(ch.name.replace(' R', ' L'), data)
                C['Wheels'].objects.link(k)
                k.parent = L
                k.matrix_local = ch.matrix_local.copy()
    if interior:
        try:
            import interior as I
        except ImportError:
            I = None
        if I:
            I.build(M, C['Interior'], kit=kit)
            if kit:
                kit_cabin.build(M, C['Interior'])
            bpy.context.view_layer.update()
            tuck_inside(C['Interior'])
    if kit:
        hood_hinge(C, hood_parts)
        for n, c in C.items():                    # lower the body over the wheels
            if n not in ('Wheels', 'Studio'):
                for o in c.objects:
                    if not o.parent:
                        o.location.z -= K.DROP
    studio.build(C['Studio'], kit)
    cams = {n: studio.camera(n, C['Studio']) for n in studio.CAMS}
    sc.camera = cams['hero_front']
    studio.cycles()
    return C, M, cams


if __name__ == '__main__':
    a = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else sys.argv[1:]
    res = float(a[a.index('--res') + 1]) if '--res' in a else .008
    out = next((x for x in a if x.endswith('.blend')), 'supra_mk4_widebody.blend' if '--kit' in a else 'supra_mk4.blend')
    t = time.time()
    car(res, kit='--kit' in a)
    bpy.ops.wm.save_as_mainfile(filepath=os.path.abspath(out), compress=True)
    ms = [o for o in bpy.data.objects if o.type == 'MESH']
    print(f'{len(ms)} mesh objects, {sum(len(o.data.polygons) for o in ms):,} faces, {time.time() - t:.0f}s -> {out}')
