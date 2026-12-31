"""Build the whole car and save supra_mk4.blend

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


def car(res=.008, interior=True):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    addon_utils.enable('cycles')
    sc = bpy.context.scene
    sc.unit_settings.system = 'METRIC'
    C = {}
    for n in COLLS:
        C[n] = bpy.data.collections.new(n)
        sc.collection.children.link(C[n])
    M = materials.make()
    P = body.build(res, log=lambda *a: None)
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
    details.build(P, M, C)
    # wheels: build one front and one rear, share the mesh data across the axle
    for tag, x, track, sp, rw, dr, big in (('front', 0, spec.TRACK_F, spec.TYRE_F, 8 * .0254, .1615, True),
                                           ('rear', spec.WHEELBASE, spec.TRACK_R, spec.TYRE_R, 9.5 * .0254, .1620, False)):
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
                k = bpy.data.objects.new(ch.name.replace(' R', ' L'), ch.data)
                C['Wheels'].objects.link(k)
                k.parent = L
                k.matrix_local = ch.matrix_local.copy()
    if interior:
        try:
            import interior as I
        except ImportError:
            I = None
        if I:
            I.build(M, C['Interior'])
            bpy.context.view_layer.update()
            tuck_inside(C['Interior'])
    studio.build(C['Studio'])
    cams = {n: studio.camera(n, C['Studio']) for n in studio.CAMS}
    sc.camera = cams['hero_front']
    studio.cycles()
    return C, M, cams


if __name__ == '__main__':
    a = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else sys.argv[1:]
    res = float(a[a.index('--res') + 1]) if '--res' in a else .008
    out = next((x for x in a if x.endswith('.blend')), 'supra_mk4.blend')
    t = time.time()
    car(res)
    bpy.ops.wm.save_as_mainfile(filepath=os.path.abspath(out), compress=True)
    ms = [o for o in bpy.data.objects if o.type == 'MESH']
    print(f'{len(ms)} mesh objects, {sum(len(o.data.polygons) for o in ms):,} faces, {time.time() - t:.0f}s -> {out}')
