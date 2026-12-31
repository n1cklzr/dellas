"""Lamps, openings, wheel wells, underbody and exterior trim."""
import math
import numpy as np
import bpy
from mathutils import Matrix
import surface as S
import body as B
from geo import (obj, piece_obj, lathe, merge, xform, frame, rbox, tube, sweep, circle, smooth_path, sdf_mesh,
                 sd_box, sd_ellipsoid, sd_capsule, rot, resample)
from panels import Piece, boundary_loops, flip, sd_poly, spline, round_poly

Y_FLIP = np.diag([1, -1, 1, 1.0])


def both(name, part, mat, coll, smooth=40, normals=None):
    """Add a +Y part and its mirror image."""
    v, f = part
    v = np.asarray(v, float)
    obj(name + ' R', v, f, mat, coll, smooth=smooth, normals=normals)
    M = np.array([1, -1, 1.0])
    obj(name + ' L', v * M, [tuple(q)[::-1] for q in f], mat, coll, smooth=smooth,
        normals=None if normals is None else normals * M)


def tunnel(pc, direction, depth, taper=0.):
    """Walls running inward from the rim of an opening."""
    v, f, b = [], [], 0
    D = np.array(direction, float) * depth
    for loop in boundary_loops(pc.f):
        P = pc.v[loop]
        c = P.mean(0)
        m = len(P)
        v += [P, P + D * .5 - (P - c) * taper * .5, P + D - (P - c) * taper]
        for r in range(2):
            for i in range(m):
                j = (i + 1) % m
                f.append((b + r * m + i, b + r * m + j, b + (r + 1) * m + j, b + (r + 1) * m + i))
        b += 3 * m
    return np.vstack(v), f


def bucket(pc, d, axis, depth, soft=.03):
    """Lamp housing: the lens patch pushed back into a bowl."""
    a = np.array(axis, float) / np.linalg.norm(axis)
    k = .012 + depth * (1 - np.exp(np.minimum(d, 0) / soft))
    return Piece(pc.v - a * k[:, None], pc.n, pc.f)


def lamp(r, depth, seg=64):
    """Reflector bowl opening toward +Y, with a bezel ring."""
    t = np.linspace(0, 1, 14)
    bowl = [(max(r * .97 * u, .0002), -depth + depth * u**2.1) for u in t]
    ring = [(r * .97, 0), (r, .0035), (r * 1.05, .0045), (r * 1.09, .001), (r * 1.09, -depth * .9)]
    return lathe(bowl, seg), lathe(ring, seg)


def dome(r, h, y=0, seg=48, back=True):
    t = np.linspace(0, np.pi / 2, 10)
    p = [(max(r * math.sin(a), .0002), y + h * math.cos(a)) for a in t]
    if back:
        p += [(r, y - .003), (.0002, y - .003)]
    return lathe(p, seg)


def headlights(P, M, coll):
    lens, hl, _ = P['_headlight']
    d = hl.sd(lens.v)
    bk = bucket(lens, d, hl.a, .150, .016)
    for s, pc in (('R', bk), ('L', flip(bk))):
        piece_obj(f'Headlight housing {s}', pc, M['lamp_black'], coll)
    ax = np.array([-.74, .20, .56])
    ax /= np.linalg.norm(ax)
    for nm, (x, y), r, dep in (('low beam', (-.520, .660), .0690, .066), ('high beam', (-.640, .528), .0600, .058)):
        # sink each unit until its whole rim clears the lens
        c0 = B.on_top(x, y)
        F0 = np.array(frame(c0, ax))
        t = np.linspace(0, 2 * np.pi, 24, endpoint=False)
        rim = (np.stack([np.cos(t) * r * 1.09, 0 * t, np.sin(t) * r * 1.09], 1) @ F0[:3, :3].T) + c0
        sink = max(S.F(*rim.T).max() * 1.05, 0) + .006
        c = c0 - ax * sink
        F = np.array(frame(c, ax))
        bowl, ring = lamp(r, dep)
        both(f'Headlight {nm} reflector', xform(bowl, F), M['reflector'], coll)
        both(f'Headlight {nm} bezel', xform(ring, F), M['chrome_dark'], coll)
        if nm == 'low beam':
            g = xform(dome(r * .52, r * .30, -dep * .42), F)
            both('Headlight projector lens', g, M['bulb_glass'], coll)
            both('Headlight projector collar', xform(lathe([(r * .52, -dep * .40), (r * .60, -dep * .38), (r * .62, -dep * .5), (r * .5, -dep * .95)], 48), F), M['chrome'], coll)
        else:
            both(f'Headlight {nm} bulb', xform(merge([lathe([(.0002, -.012), (.0045, -.014), (.0055, -.020), (.0055, -dep)], 20)]), F), M['bulb_glass'], coll)
            both(f'Headlight {nm} shield', xform(lathe([(.0002, -.006), (.0085, -.0075), (.0092, -.013)], 24), F), M['chrome'], coll)


def taillights(P, M, coll):
    tl = P['_taillight'][0]
    d = sd_poly(tl.v[:, [1, 2]], B.TAIL)
    ax = np.array([.97, .22, .06])
    bk = bucket(tl, d, ax, .050, .012)
    for s, pc in (('R', bk), ('L', flip(bk))):
        piece_obj(f'Tail lamp housing {s}', pc, M['lamp_black'], coll)
    for nm, y, z, r, mat in (('brake', .716, .764, .0610, 'lamp_red'), ('tail', .588, .768, .0610, 'lamp_red'),
                             ('indicator', .472, .773, .0485, 'lamp_amber'), ('reverse', .388, .783, .0300, 'lamp_clear')):
        c = B.on_rear(y, z)
        n = S.normal(c[None])[0]
        n = n * [1, .8, .6]
        n /= np.linalg.norm(n)
        F = np.array(frame(c - n * .012, n))
        # ribbed disc lens with a small centre bullseye
        p = [(.0002, .004)]
        k = 7
        for i in range(k):
            a, b = r * .92 * (i + .15) / k, r * .92 * (i + .85) / k
            lift = -.006 * ((i + .5) / k)**2
            p += [(a, .0032 + lift), ((a + b) / 2, .0046 + lift), (b, .0032 + lift)]
        p += [(r * .94, -.004), (r * .94, -.016)]
        both(f'Tail lamp {nm}', xform(lathe(p, 72), F), M[mat], coll, smooth=20)
        both(f'Tail lamp {nm} ring', xform(lathe([(r * .94, -.016), (r * .955, .001), (r * 1.0, .003), (r * 1.05, .000), (r * 1.08, -.012), (r * 1.08, -.03)], 72), F),
             M['chrome_dark'], coll)


def front_openings(P, M, coll):
    # central mouth: duct walls, radiator, slatted grille and a mesh behind it
    from panels import mirror
    for key, depth in (('_mouth', .13), ('_duct', .11)):
        h = P[key][0]
        if key == '_mouth':
            full = mirror(h)
            obj('Bumper mouth duct', *tunnel(full, (1, 0, 0), depth, .03), M['black_plastic'], coll)
            piece_obj('Radiator', Piece(full.v + [depth, 0, 0], full.n, full.f), M['void'], coll)
        else:
            both('Bumper side duct', tunnel(h, (1, 0, 0), depth, .05), M['black_plastic'], coll)
            both('Side duct back', (h.v + [depth, 0, 0], h.polys()), M['void'], coll)

    def bars(poly, zs, mir, x_in, name):
        parts = []
        for z in zs:
            ys = np.linspace(-.45 if mir else .40, .80, 260)
            ins = sd_poly(np.stack([ys, np.full_like(ys, z)], 1), poly) < -.001
            ys = ys[ins]
            if mir:
                ys = np.linspace(-ys.max(), ys.max(), 60)
            else:
                ys = np.linspace(ys.min(), ys.max(), 24)
            x = np.array([B.on_front(abs(y), z)[0] for y in ys]) + x_in
            sec = np.array([(-.011, -.0016), (.011, -.0022), (.011, .0022), (-.011, .0016), (-.0125, 0)])
            path = np.stack([x, ys, np.full_like(ys, z)], 1)
            parts.append(sweep(path, sec, up=(0, 0, 1)))
        v, f = merge(parts)
        if mir:
            obj(name, v, f, M['black_plastic'], coll, smooth=30)
        else:
            both(name, (v, f), M['black_plastic'], coll, smooth=30)
    bars(B.MOUTH, np.arange(.236, .39, .0215), True, .050, 'Mouth grille slats')
    bars(B.DUCT, np.arange(.246, .325, .0190), False, .045, 'Side duct slats')
    # radiator fins behind the slats
    parts = []
    for y in np.arange(-.37, .372, .0125):
        x = B.on_front(abs(y), .31)[0] + .118
        parts.append(xform(rbox((.012, .0022, .150), .0008, 1), Matrix.Translation((x, y, .305))))
    obj('Radiator fins', *merge(parts), M['alu'], coll, smooth=30)

    # fog and indicator cluster behind its clear lens
    fg = P['_foglight'][0]
    d = sd_poly(fg.v[:, [1, 2]], B.FOG)
    bk = bucket(fg, d, (-.95, .30, 0), .052, .010)
    for s, pc in (('R', bk), ('L', flip(bk))):
        piece_obj(f'Fog lamp housing {s}', pc, M['reflector_soft'], coll)
    c = B.on_front(.556, .417) + np.array([.020, 0, 0])
    F = np.array(frame(c, (-.98, .12, .0)))
    bowl, ring = lamp(.0330, .030)
    both('Fog lamp reflector', xform(bowl, F), M['reflector'], coll)
    both('Fog lamp bezel', xform(ring, F), M['chrome_dark'], coll)
    both('Fog lamp glass', xform(dome(.0315, .005, -.004), F), M['bulb_glass'], coll)
    # amber indicator block with vertical flutes, following the bumper curve
    ys = np.linspace(.628, .782, 78)
    front = np.array([B.on_front(y, .416) for y in ys])
    n = S.normal(front)
    zt = np.interp(ys, [.628, .70, .782], [.449, .447, .428])
    zb = np.interp(ys, [.628, .70, .782], [.383, .384, .396])
    fl = .010 + .0022 * np.abs(np.sin(np.arange(78) * np.pi / 6))
    base = front - n * fl[:, None]
    v = []
    for b, a_, c_, nn in zip(base, zt, zb, n):
        for z, back in ((c_, .010), (c_ + .004, 0), (a_ - .004, 0), (a_, .010), (a_, .035), (c_, .035)):
            v.append([b[0] - nn[0] * back, b[1] - nn[1] * back, z])
    v = np.array(v)
    f = [(i * 6 + a, i * 6 + (a + 1) % 6, (i + 1) * 6 + (a + 1) % 6, (i + 1) * 6 + a) for i in range(77) for a in range(6)]
    f += [tuple(range(6))[::-1], tuple(77 * 6 + a for a in range(6))]
    both('Front indicator', (v, [q[::-1] for q in f]), M['lamp_amber'], coll, smooth=25)


def rear_openings(P, M, coll):
    from panels import mirror
    pl = mirror(P['_plate'][0])
    obj('Plate recess walls', *tunnel(pl, (-1, 0, 0), .028, .04), M['paint'], coll)
    piece_obj('Plate recess back', Piece(pl.v - [.028, 0, 0], pl.n, pl.f), M['paint'], coll)
    x = B.on_rear(0, .48)[0] - .020
    v, f = xform(rbox((.004, .330, .118), .003, 2), Matrix.Translation((x, 0, .482)))
    obj('Number plate', v, f, M['plate'], coll)
    plate_text('MK4 A80', (x + .0024, 0, .482), .072, M, coll, 1)
    for y in (-.13, .13):
        v, f = xform(lathe([(.0001, .0035), (.004, .0032), (.0052, .001), (.0052, -.002)], 20), frame((x + .002, y, .530), (1, 0, 0)))
        obj('Plate bolt', v, f, M['chrome'], coll)
    # side intake duct with a splitter vane
    sc = P['_scoop'][0]
    both('Side intake duct', tunnel(sc, (.80, -.60, 0), .11, .25), M['black_plastic'], coll)
    both('Side intake back', (sc.v + np.array([.80, -.60, 0]) * .10, sc.polys()), M['void'], coll)


def plate_text(t, loc, size, M, coll, sx):
    cu = bpy.data.curves.new('Plate text', 'FONT')
    cu.body, cu.size, cu.extrude, cu.align_x, cu.align_y = t, size, .0008, 'CENTER', 'CENTER'
    o = bpy.data.objects.new('Plate text', cu)
    coll.objects.link(o)
    o.location = loc
    o.rotation_euler = (math.pi / 2, 0, math.pi / 2 * sx)
    cu.materials.append(M['plate_ink'])


def wheel_wells(M, coll):
    for nm, (cx, cz, r) in (('front', S.ARCH_F), ('rear', S.ARCH_R)):
        ang = np.linspace(math.radians(-27), math.radians(207), 70)
        R = r + .006
        out, inn = [], []
        for a in ang:
            x, z = cx + R * math.cos(a), cz + R * math.sin(a)
            w = B.on_side(x, max(z, float(S.Z_SILL(x)) + .05))[1] - .014
            out.append((x, w, z))
            inn.append((x, .50, z))
        m = len(ang)
        v = np.array(out + inn + [(cx, .50, cz - .1)])
        f = [(i + 1, i, m + i, m + i + 1) for i in range(m - 1)]
        f += [(m + i, 2 * m, m + i + 1) for i in range(m - 1)]
        both(f'Wheel well {nm}', (v, [q[::-1] for q in f]), M['liner'], coll, smooth=60)


def underbody(M, coll, kit=False):
    xs = np.linspace(-.66, 3.40, 170)
    v, f = [], []
    for x in xs:
        z = float(S.Z_SILL(x)) + .006
        w = .62 + .10 * S.step(-.66, -.40, x) + .125 * S.step(.34, .42, x) - .16 * S.step(3.0, 3.44, x)
        for cx, cz, r in (S.ARCH_F, S.ARCH_R):
            if abs(x - cx) < r + .012:
                w = .50
        v += [(x, -w, z), (x, -.16, z + .012), (x, -.13, z + .07), (x, .13, z + .07), (x, .16, z + .012), (x, w, z)]
    for i in range(len(xs) - 1):
        for k in range(5):
            f.append((i * 6 + k, i * 6 + k + 1, (i + 1) * 6 + k + 1, (i + 1) * 6 + k))
    obj('Floor pan', v, f, M['liner'], coll, smooth=30)
    # exhaust: downpipe, resonator, silencer and one big tip on the right
    p = smooth_path([(.30, .10, .215), (.9, .06, .215), (2.2, .03, .215), (2.55, .10, .235)] + ([] if kit else [(2.95, .34, .260), (3.12, .47, .262)]))
    obj('Exhaust pipe', *tube(p, .036, 20, up=(0, 1, 0)), M['steel'], coll)
    v, f = xform(lathe([(.0001, .24), (.050, .24), (.062, .225), (.062, -.225), (.050, -.24), (.0001, -.24)], 40), frame((1.55, .045, .215), (1, 0, 0)))
    obj('Resonator', v, f, M['steel'], coll)
    if not kit:
        v, f = xform(rbox((.24, .46, .15), .06, 6), Matrix.Translation((3.20, .38, .262)))
        obj('Silencer', v, f, M['steel'], coll)
        t = [(.0001, -.08), (.0465, -.08), (.0475, .125), (.0500, .1335), (.0540, .1340), (.0560, .128), (.0555, -.05), (.040, -.10)]
        v, f = xform(lathe(t, 72), np.array(frame((3.385, .520, .262), (1, 0, 0))) @ np.diag([1.25, 1, 1, 1]))
        obj('Exhaust tip', v, f, M['chrome'], coll, smooth=35)
    # rear diffuser strakes, driveshaft, differential, arms
    obj('Propeller shaft', *tube([(1.1, 0, .275), (2.40, 0, .290)], .034, 24, up=(0, 1, 0)), M['iron'], coll)
    obj('Differential', *xform(rbox((.30, .20, .17), .055, 5), Matrix.Translation((2.56, 0, .295))), M['alu'], coll)
    for cx, nm in ((0, 'front'), (2.55, 'rear')):
        arm = merge([tube([(cx - .16, .42, .235), (cx, .69, .215)], .016, 12), tube([(cx + .16, .42, .235), (cx, .69, .215)], .016, 12),
                     tube([(cx + .02, .20, .30), (cx + .01, .70, .318)], .015, 12)])
        both(f'Suspension arms {nm}', arm, M['iron'], coll)
        t_ = np.linspace(0, 1, 160)
        coil = np.stack([cx + .02 + .052 * np.cos(t_ * 6 * 2 * np.pi), .535 + .052 * np.sin(t_ * 6 * 2 * np.pi), .30 + .26 * t_], 1)
        both(f'Spring {nm}', tube(coil, .0065, 8), M['spring'], coll)


def mirrors(M, coll, skin='paint'):
    base = B.on_side(.800, .925) + np.array([0, -.004, 0])
    c = np.array([.785, .905, .985])
    R = rot('Z', 9)

    def shell(p):
        q = (p - c) @ R
        d = sd_ellipsoid(q, (0, 0, 0), (.098, .118, .072))
        d = np.maximum(d, q[..., 0] - .040 + .10 * q[..., 1]**2)          # flat glass side
        d = S.smax(d, -q[..., 2] - .052, .03)
        d = S.smax(d, q[..., 2] - .058, .03)
        foot = sd_capsule(p, base + [0.01, -.03, -.004], c + [0.0, -.055, -.032], .021)
        return S.smin(d, foot, .035)
    v, f, n = sdf_mesh(shell, c - [.12, .20, .13], c + [.08, .14, .09], .0045)
    both('Door mirror', (v, f), M[skin], coll, normals=n)
    g = spline([(-.092, -.030), (-.080, .036), (0, .048), (.082, .034), (.098, -.012), (.060, -.040), (-.04, -.042)], n=8)
    v = np.stack([np.zeros(len(g)), g[:, 0], g[:, 1]], 1)
    T = Matrix.Translation(c) @ Matrix.Rotation(math.radians(9), 4, 'Z') @ Matrix.Translation((.0405, 0, 0))
    both('Mirror glass', xform((v, [tuple(range(len(v)))]), T), M['mirror'], coll)
    rim = np.vstack([v, v[:1]])[:-1]
    both('Mirror rim', xform(sweep(rim, circle(.0032, 8), up=(1, 0, 0), closed=True), T), M['black_plastic'], coll)


def wipers(M, coll, jets=True):
    for i, (pv, tip) in enumerate((((.60, -.42), (.735, .215)), ((.565, .10), (.690, .585)))):
        a = B.on_top(*pv) + [0, 0, .012]
        n = 14
        t = np.linspace(0, 1, n)
        pts = []
        # arm runs over the glass, blade lies along the base of the screen
        for u in t:
            x, y = pv[0] + (tip[0] - pv[0]) * u, pv[1] + (tip[1] - pv[1]) * u
            q = B.on_top(x, y)
            pts.append(q + S.normal(q[None])[0] * (.016 + .010 * math.sin(math.pi * u)))
        pts = np.array(pts)
        h = int(n * .62)
        sec = np.array([(-.0065, -.002), (.0065, -.002), (.005, .003), (-.005, .003)])
        obj(f'Wiper arm {i + 1}', *sweep(pts[:h + 1], sec, scale=np.linspace(1.25, .75, h + 1)), M['black_satin'], coll, smooth=30)
        bl = []
        for u in np.linspace(.18, 1.06, 26):
            x, y = pv[0] + (tip[0] - pv[0]) * u + .012, pv[1] + (tip[1] - pv[1]) * u
            q = B.on_top(x, y)
            bl.append(q + S.normal(q[None])[0] * .0075)
        obj(f'Wiper blade {i + 1}', *sweep(np.array(bl), np.array([(-.004, .004), (-.0012, -.007), (.0012, -.007), (.004, .004)])), M['rubber'], coll, smooth=30)
        obj(f'Wiper pivot {i + 1}', *xform(dome(.014, .009, .012), frame(a - [0, 0, .014], (0, -.2, 1), up=(1, 0, 0))), M['black_satin'], coll)
    # washer jets on the hood
    for y in (-.24, .24) if jets else ():
        q = B.on_top(.36, y)
        obj('Washer jet', *xform(rbox((.026, .017, .009), .004, 3), Matrix.Translation(q + [0, 0, .003])), M['black_plastic'], coll)
    # rear wiper
    q = [B.on_top(3.16 - .05 * u, .02 + .40 * u) for u in np.linspace(0, 1, 14)]
    q = np.array(q)
    q = q + S.normal(q) * .012
    obj('Rear wiper', *sweep(q, np.array([(-.007, -.003), (.007, -.003), (.004, .004), (-.004, .004)]), scale=np.linspace(1.3, .7, 14)), M['black_satin'], coll, smooth=30)


def airfoil(n=30, t=.13):
    """Inverted cambered section, chord 1, leading edge at x = -0.5."""
    u = (1 - np.cos(np.linspace(0, np.pi, n))) / 2
    th = 5 * t * (.2969 * np.sqrt(u) - .126 * u - .3516 * u**2 + .2843 * u**3 - .1015 * u**4) + .004 * u
    cam = -.05 * np.sin(np.pi * u)
    top = np.stack([u - .5, cam + th], 1)
    bot = np.stack([u - .5, cam - th], 1)[1:-1][::-1]
    return np.vstack([top, bot])


def wing(M, coll):
    """The factory hoop wing: one tapered blade that turns down into both uprights."""
    zt, yt = 1.158, .690
    half = [(3.405, .640, .905), (3.418, .668, .960), (3.440, .690, 1.030), (3.458, .688, 1.092),
            (3.466, .660, 1.136), (3.468, .600, 1.158), (3.462, .450, 1.170), (3.455, .230, 1.177), (3.452, 0, 1.179)]
    half = [(x - .065, y, z) for x, y, z in half]
    p = smooth_path(half + [(x, -y, z) for x, y, z in half[-2::-1]], 9)
    s = np.abs(np.linspace(-1, 1, len(p)))
    z = p[:, 2]
    chord = .150 + .115 * S.step(1.10, .92, z) + .012 * (1 - s)
    thick = chord * (1.0 - .18 * S.step(1.12, .95, z))
    sec = airfoil()
    # frame each section so the chord stays along X and thickness is across the path
    T = np.gradient(p, axis=0)
    T[:, 0] = 0
    T /= np.linalg.norm(T, axis=1, keepdims=True)
    N = np.stack([np.zeros(len(p)), T[:, 2], -T[:, 1]], 1)            # outward normal of the hoop
    pitch = -.09 * S.step(1.05, 1.15, z)
    cx = np.stack([np.cos(pitch), np.zeros(len(p)), -np.sin(pitch)], 1)
    V = p[:, None] + cx[:, None] * (sec[None, :, :1] * chord[:, None, None]) + N[:, None] * (sec[None, :, 1:] * thick[:, None, None])
    k = len(sec)
    f = []
    for i in range(len(p) - 1):
        for a in range(k):
            b = (a + 1) % k
            f.append((i * k + a, (i + 1) * k + a, (i + 1) * k + b, i * k + b))
    f += [tuple(range(k)), tuple((len(p) - 1) * k + a for a in range(k))[::-1]]
    V = V.reshape(-1, 3)
    c = V[f[len(f) // 2][0]] - p[len(p) // 2]
    q = np.array([V[i] for i in f[len(f) // 2]])
    nn = np.cross(q[1] - q[0], q[2] - q[0])
    if nn @ (q.mean(0) - p[len(p) // 2]) < 0:
        f = [t_[::-1] for t_ in f]
    obj('Rear wing', V, f, M['paint'], coll, smooth=50)
    # high level brake lamp set in the trailing edge
    x = 3.387 + .083
    obj('Wing brake lamp', *xform(rbox((.012, .26, .011), .003, 3), Matrix.Translation((x - .002, 0, 1.171))), M['lamp_red'], coll)


def small_trim(P, M, coll):
    # outer weatherstrip along the base of the door glass
    q = np.array([B.on_side(x, float(np.interp(x, [.8, 1.1, 1.5, 2.0], [.908, .907, .911, .919])) - .0085) for x in np.linspace(.905, 1.972, 60)])
    q = q + S.normal(q) * .0006
    sec = np.array([(.0030, -.0062), (.0036, 0), (.0024, .0066), (-.003, .0066), (-.003, -.0062)])
    both('Belt weatherstrip', sweep(q, sec * [-1, 1], up=(0, 0, 1)), M['black_satin'], coll, smooth=35)
    # door handle backing and key barrel
    for s in (1, -1):
        q = B.on_side(1.745, .790)
        F = np.array(frame(q * [1, s, 1], (0, s, .12)))
        obj('Door lock', *xform(lathe([(.0001, .0008), (.0095, .0010), (.0115, .0004), (.012, -.004)], 32), F), M['chrome_dark'], coll)
        obj('Door lock slot', *xform(rbox((.0018, .001, .009), .0004, 1), F @ np.array(Matrix.Translation((0, .0012, 0)))), M['void'], coll)
    # fuel door ring, left rear quarter
    pts = np.array([B.on_side(x, z) for x, z in B.FUEL[::2]])
    n = S.normal(pts)
    q = (pts - n * .0006) * [1, -1, 1]
    obj('Fuel door seam', *sweep(q, circle(.0017, 6), up=(0, 1, 0), closed=True), M['void'], coll)
    # hatch lock, antenna stub, tow cover seam
    q = B.on_rear(0, .800)
    obj('Hatch lock', *xform(lathe([(.0001, .002), (.011, .002), (.013, 0), (.013, -.004)], 32), frame(q, (1, 0, .1))), M['chrome_dark'], coll)
    q = B.on_top(3.10, -.700)
    obj('Antenna base', *xform(lathe([(.0001, .016), (.0045, .015), (.0075, .006), (.0125, .003), (.013, -.004)], 24), frame(q, S.normal(q[None])[0], up=(1, 0, 0))), M['black_satin'], coll)


def build(P, M, C):
    headlights(P, M, C['Lights'])
    taillights(P, M, C['Lights'])
    front_openings(P, M, C['Trim'])
    rear_openings(P, M, C['Trim'])
    wheel_wells(M, C['Underbody'])
    underbody(M, C['Underbody'])
    mirrors(M, C['Trim'])
    wipers(M, C['Trim'])
    wing(M, C['Trim'])
    small_trim(P, M, C['Trim'])
