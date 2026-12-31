"""Wide-body version: aero, arches, lamps and trim. An original design."""
import math
import numpy as np
import bpy
from mathutils import Matrix
import surface as S
import body as B
import details as D
from details import both, tunnel, bucket, lamp, airfoil, Y_FLIP
from geo import (obj, piece_obj, lathe, merge, xform, frame, rbox, tube, sweep, circle, smooth_path, sdf_mesh, sd_box,
                 sd_capsule, resample, rot)
from panels import Piece, boundary_loops, flip, mirror, sd_poly, spline, round_poly

DROP = .022                                     # body sits this much lower than stock
LIP_F, LIP_R = .950, .990                       # half width at the arch lips
FLARE = {'front': (S.ARCH_F, LIP_F, .098, -24, 204), 'rear': (S.ARCH_R, LIP_R, .102, -24, 204)}


def plate(poly, t, M44, seg=None):
    """Flat plate from a 2D outline (local X, Z), thickness along local Y, edges eased."""
    p = np.asarray(poly, float)
    a = np.roll(p, -1, 0) - np.roll(p, 1, 0)
    n = np.stack([a[:, 1], -a[:, 0]], 1)
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)
    if (p[:, 0] * np.roll(p[:, 1], -1) - np.roll(p[:, 0], -1) * p[:, 1]).sum() < 0:
        n = -n
    e = min(.0012, t * .3)
    rings = [(p - n * e, -t / 2), (p, -t / 2 + e), (p, t / 2 - e), (p - n * e, t / 2)]
    k = len(p)
    v = np.vstack([np.stack([q[:, 0], np.full(k, y), q[:, 1]], 1) for q, y in rings])
    f = [(r * k + i, r * k + (i + 1) % k, (r + 1) * k + (i + 1) % k, (r + 1) * k + i) for r in range(3) for i in range(k)]
    f += [tuple(range(k))[::-1], tuple(3 * k + i for i in range(k))]
    # orient outward
    c = v.mean(0)
    q = v[list(f[0])]
    if np.cross(q[1] - q[0], q[2] - q[0]) @ (q.mean(0) - c) < 0:
        f = [g[::-1] for g in f]
    return xform((v, f), M44)


def flares(M, coll):
    """Bolt-on arches: each grows out of the panel to a common lip plane, with a
    stepped outer edge, a crease and a row of fasteners."""
    for nm, ((cx, cz, r), lip, w, a0, a1) in FLARE.items():
        r0 = r + B.ARCH_GROW[nm] - .012
        th = np.radians(np.linspace(a0, a1, 132))
        s = np.array([0, .04, .10, .18, .28, .38, .48, .58, .68, .78, .86, .92, .96, 1.0])
        V = []
        for t in th:
            c_, s_ = math.cos(t), math.sin(t)
            x0, z0 = cx + r0 * c_, cz + r0 * s_
            zq = lambda z, x: max(z, float(S.Z_SILL(x)) + .035)
            # the flare narrows toward its feet
            ww = w * (.62 + .38 * math.sin(max(min((t - th[0]) / (th[-1] - th[0]), 1), 0) * math.pi) ** .7)
            base = np.array([B.on_side(cx + (r0 + ww * u) * c_, zq(cz + (r0 + ww * u) * s_, cx + (r0 + ww * u) * c_))[1] for u in s])
            grow = lip - base[0]
            prof = (1 - s) ** 1.75 * .82 + (1 - s) * .18
            y = base + np.maximum(grow, .012) * prof + .0065
            y += .0040 * np.exp(-((s - .30) / .07) ** 2)                    # crease line
            ring = [(cx + (r0 + ww * u) * c_, yy, cz + (r0 + ww * u) * s_) for u, yy in zip(s, y)]
            # outer step down to the panel, inner lip rolled in toward the wheel
            xo, zo = cx + (r0 + ww * 1.012) * c_, cz + (r0 + ww * 1.012) * s_
            tail = [(xo, y[-1] - .0015, zo), (xo, base[-1] - .004, zo)]
            head = [(x0 - .004 * c_, lip - .055, z0 - .004 * s_), (x0 - .006 * c_, lip - .012, z0 - .006 * s_), (x0 - .003 * c_, lip + .0030, z0 - .003 * s_)]
            V.append(head + ring + tail)
        V = np.array(V)
        k = V.shape[1]
        f = [(i * k + j, i * k + j + 1, (i + 1) * k + j + 1, (i + 1) * k + j) for i in range(len(th) - 1) for j in range(k - 1)]
        f += [tuple(range(k)), tuple((len(th) - 1) * k + j for j in range(k))[::-1]]
        both(f'Wide arch {nm}', (V.reshape(-1, 3), f), M['paint'], coll, smooth=38)
        parts, wash = [], []
        for t in np.linspace(math.radians(a0 + 16), math.radians(a1 - 16), 11):
            i = int(np.argmin(abs(th - t)))
            p = V[i, 3 + 10]
            q = V[i, 3 + 9]
            tan = V[min(i + 1, len(th) - 1), 13] - V[max(i - 1, 0), 13]
            n = np.cross(tan, p - q)
            n = n * np.sign(n[1]) / np.linalg.norm(n)
            F = np.array(frame((p + q) / 2, n))
            wash.append(xform(lathe([(.0001, .0010), (.0098, .0010), (.0108, 0), (.0108, -.004)], 24), F))
            parts.append(xform(lathe([(.0001, .0030), (.0026, .0030), (.0030, .0046), (.0056, .0046), (.0066, .0034), (.0066, 0)], 18), F))
        both(f'Arch washers {nm}', merge(wash), M['black_satin'], coll)
        both(f'Arch bolts {nm}', merge(parts), M['titanium'], coll, smooth=25)


def ground_plan(z, out, y_max, n=70):
    """Nose plan curve at height z pushed forward by out(y)."""
    y = np.linspace(0, y_max, n)
    return np.stack([S.nose_x(y, np.full(n, z)) - np.array([out(v) for v in y]), y], 1)


def front_aero(M, coll):
    # splitter: carbon blade with a raised edge, fences and tie rods
    edge = ground_plan(.24, lambda y: .078 + .020 * (y / .86) ** 2, .80)
    edge = np.vstack([edge, [(-.420, .915), (-.360, .925), (-.352, .890)]])
    edge = np.vstack([resample(edge[:70], 60), edge[70:]])
    back = np.array([(-.352, 0)])
    half = np.vstack([edge, [(-.352, .60)], back])
    full = np.vstack([half[:-1], (half[:-1] * [1, -1])[::-1][:-1]])
    z0 = .148
    k = len(full)
    v = np.vstack([np.column_stack([full, np.full(k, z)]) for z in (z0, z0 + .0095)])
    f = [tuple(range(k)), tuple(range(k, 2 * k))[::-1]] + [(i, k + i, k + (i + 1) % k, (i + 1) % k) for i in range(k)]
    obj('Front splitter', v, [q[::-1] for q in f], M['carbon'], coll, smooth=30)
    # rolled leading edge
    e3 = np.vstack([(edge * [1, -1])[::-1][:-1], edge])
    obj('Splitter edge', *sweep(np.column_stack([e3, np.full(len(e3), z0 + .005)]), circle(.0066, 10)), M['satin_carbon'], coll)
    for s in (1, -1):
        fen = round_poly([(-.110, 0), (-.085, .088), (.105, .118), (.120, 0)], [.004, .030, .012, .004])
        T = Matrix.Translation((-.470, s * .905, z0 + .006)) @ Matrix.Rotation(s * math.radians(14), 4, 'Z')
        obj('Splitter fence', *plate(fen, .0055, T), M['carbon'], coll, smooth=30)
        for y in (.255, .435):
            a = B.on_front(y, .200) + [-.002, 0, 0]
            b = np.array([S.nose_x(y, .24) - .052, y, z0 + .010])
            a, b = a * [1, s, 1], b * [1, s, 1]
            ax = (b - a) / np.linalg.norm(b - a)
            rod = tube([a + ax * .012, b - ax * .012], .0042, 12, up=(0, 1, 0))
            ends = [xform(lathe([(.0001, .012), (.0060, .011), (.0072, 0), (.0060, -.011), (.0001, -.012)], 14), frame(q, ax, up=(0, 1, 0))) for q in (a + ax * .006, b - ax * .006)]
            obj('Splitter tie rod', *merge([rod] + ends), M['titanium'], coll)
    # stacked canards wrapping the bumper corner
    for i, (z_a, z_b, wd) in enumerate(((.300, .372, .072), (.396, .468, .058))):
        pts = []
        for u in np.linspace(0, 1, 26):
            y = .700 + .125 * u
            z = z_a + (z_b - z_a) * u ** 1.25
            try:
                p = B.on_front(y, z)
            except IndexError:
                p = B.on_side(-.62 + .2 * u, z)
            pts.append(p)
        pts = np.array(pts)
        n = S.normal(pts)
        n[:, 2] *= .2
        n /= np.linalg.norm(n, axis=1, keepdims=True)
        wdt = wd * np.sin(np.linspace(.35, math.pi * .93, 26)) ** .6
        out = pts + n * wdt[:, None] + np.array([0, 0, .012])
        t = np.array([0, 0, .0030])
        m = len(pts)
        v = np.vstack([pts - n * .010 - t, out - t, out + t, pts - n * .010 + t])
        f = [(a * m + j, a * m + j + 1, ((a + 1) % 4) * m + j + 1, ((a + 1) % 4) * m + j) for a in range(4) for j in range(m - 1)]
        f += [(0, m, 2 * m, 3 * m), (4 * m - 1, 3 * m - 1, 2 * m - 1, m - 1)]
        both(f'Canard {i + 1}', (v, f), M['carbon'], coll, smooth=30)
        both(f'Canard edge {i + 1}', tube(out, .0040, 8), M['satin_carbon'], coll)


def openings(P, M, coll):
    mouth = mirror(P['_mouth'][0])
    v, f = tunnel(mouth, (1, 0, 0), .34, .03)
    v = np.array(v)
    v[:, 0] = np.minimum(v[:, 0], -.650)
    obj('Kit mouth duct', v, f, M['black_plastic'], coll)
    piece_obj('Kit mouth back', Piece(np.column_stack([np.full(len(mouth.v), -.655), mouth.v[:, 1:]]), mouth.n, mouth.f), M['void'], coll)
    duct = P['_duct'][0]
    both('Kit side duct', tunnel(duct, (1, 0, 0), .13, .06), M['black_plastic'], coll)
    both('Kit side duct back', (duct.v + [.13, 0, 0], duct.polys()), M['void'], coll)
    # carbon rims round the openings
    for nm, pc, sym in (('Mouth surround', mouth, False), ('Duct surround', duct, True)):
        for lp in boundary_loops(pc.f):
            path = pc.v[lp][::2] + [-.0015, 0, 0]
            part = tube(path, .0062, 10, closed=True, up=(1, 0, 0))
            both(nm, part, M['satin_carbon'], coll) if sym else obj(nm, *part, M['satin_carbon'], coll)
    # hexagonal mesh across the openings
    for nm, poly, sym, xin in (('Mouth mesh', B.MOUTH_K, True, .030), ('Duct mesh', B.DUCT_K, False, .045)):
        parts, h = [], .0155
        for row in range(24):
            for col in range(-46 if sym else 16, 47):
                cy = col * h * math.sqrt(3) + (row % 2) * h * math.sqrt(3) / 2
                cz = .200 + row * h * 1.5
                for a in (90, 210, 330):
                    y1, z1 = cy, cz + h * 0
                    ca, sa = math.cos(math.radians(a)), math.sin(math.radians(a))
                    # each hexagon owns three of its spokes, giving a honeycomb of thin walls
                    p0 = np.array([y1 + ca * h, z1 + sa * h])
                    b = math.radians(a + 60)
                    p1 = np.array([y1 + math.cos(b) * h, z1 + math.sin(b) * h])
                    q = np.array([[abs(p0[0]), p0[1]], [abs(p1[0]), p1[1]]]) if sym else np.array([p0, p1])
                    if (sd_poly(q, poly) < .004).all():
                        x0, x1 = (S.nose_x(np.array([abs(p[0])]), np.array([.34]))[0] + xin for p in (p0, p1))
                        parts.append(sweep(np.array([(x0, *p0), (x1, *p1)]), np.array([(-.0009, -.004), (.0009, -.004), (.0009, .004), (-.0009, .004)]), up=(1, 0, 0), cap=False))
        part = merge(parts)
        obj(nm, *part, M['black_satin'], coll, smooth=30) if sym else both(nm, part, M['black_satin'], coll, smooth=30)
    # intercooler: core, fins, end tanks and pipes
    x = -.735
    core = [xform(rbox((.060, .74, .0060), .0015, 1), Matrix.Translation((x, 0, z))) for z in np.arange(.222, .452, .0165)]
    obj('Intercooler bars', *merge(core), M['alu'], coll, smooth=30)
    fins = []
    for z in np.arange(.2302, .444, .0165):
        ys = np.arange(-.368, .369, .0052)
        zz = z + np.where(np.arange(len(ys)) % 2, .0048, -.0048)
        pth = np.column_stack([np.full(len(ys), x - .024), ys, zz])
        fins.append(sweep(pth, np.array([(-.0003, -.004), (.0003, -.004), (.0003, .004), (-.0003, .004)]), up=(1, 0, 0), cap=False))
    obj('Intercooler fins', *merge(fins), M['steel'], coll, smooth=None)
    for s in (1, -1):
        obj('Intercooler tank', *xform(rbox((.074, .070, .238), .030, 5), Matrix.Translation((x + .004, s * .398, .336))), M['alu'], coll)
    # fabric tow strap through the lower lip
    a = B.on_front(.300, .268) * [1, -1, 1]
    loop = smooth_path([tuple(a + [.050, 0, 0]), tuple(a + [-.020, 0, .002]), tuple(a + [-.082, 0, -.014]), tuple(a + [-.102, 0, -.030]), tuple(a + [-.086, 0, -.043]), tuple(a + [-.020, 0, -.030]), tuple(a + [.050, 0, -.020])], 10)
    obj('Tow strap', *sweep(loop, np.array([(-.0150, -.0014), (.0150, -.0014), (.0150, .0014), (-.0150, .0014)]), up=(0, 0, 1)), M['harness'], coll, smooth=50)
    # vents: slats in the hood, on the fenders and in the rear corners
    q = P['_hood_vent_mid'][0]
    hood = []
    for x in np.linspace(-.425, -.262, 6):
        yy = np.linspace(-.225, .225, 40)
        ok = sd_poly(np.stack([np.full(40, x), abs(yy)], 1), B.VENT_MID) < .002
        yy = yy[ok]
        if len(yy) < 4:
            continue
        pth = np.array([B.on_top(x, abs(y)) * [1, 0, 1] + [0, y, 0] for y in yy])
        hood.append(sweep(pth + [0, 0, -.0045], np.array([(-.0170, -.0080), (.0150, .0032), (.0160, .0010), (-.0160, -.0100)]) * [-1, 1], up=(0, 0, 1)))
    hoods = [obj('Hood vent slats', *merge(hood), M['carbon'], coll, smooth=30)]
    side = []
    for x in np.linspace(-.095, .135, 8):
        yy = np.linspace(.28, .48, 40)
        yy = yy[sd_poly(np.stack([np.full(40, x), yy], 1), B.VENT_SIDE) < .002]
        if len(yy) < 4:
            continue
        pth = np.array([B.on_top(x, y) for y in yy])
        side.append(sweep(pth + [0, 0, -.0045], np.array([(-.0170, -.0080), (.0150, .0032), (.0160, .0010), (-.0160, -.0100)]) * [-1, 1], up=(0, 0, 1)))
    v, f = merge(side)
    for s in (1, -1):
        hoods.append(obj('Hood side louvres', v * [1, s, 1], f if s > 0 else [g[::-1] for g in f], M['carbon'], coll, smooth=30))
    fv = []
    for x in np.linspace(-.120, .145, 9):
        pth = np.array([B.on_top(x, y) for y in np.linspace(.704, .794, 14)])
        fv.append(sweep(pth + [0, 0, -.004], np.array([(-.0165, -.0085), (.0145, .0034), (.0155, .0012), (-.0155, -.0105)]) * [-1, 1], up=(0, 0, 1)))
    both('Fender louvres', merge(fv), M['carbon'], coll, smooth=30)
    rv = P['_rear_vent'][0]
    both('Rear vent duct', tunnel(rv, (-1, -.25, 0), .10, .10), M['black_plastic'], coll)
    both('Rear vent back', (rv.v + np.array([-1, -.25, 0]) * .10, rv.polys()), M['void'], coll)
    sl = []
    for z in np.linspace(.372, .505, 5):
        yy = np.linspace(.60, .80, 40)
        yy = yy[sd_poly(np.stack([yy, np.full(40, z)], 1), B.REAR_VENT) < .002]
        pth = np.array([B.on_rear(y, z) for y in yy]) + [-.012, 0, 0]
        sl.append(sweep(pth, np.array([(-.012, -.0025), (.012, .0010), (.012, .0035), (-.012, 0)]), up=(0, 0, 1)))
    both('Rear vent slats', merge(sl), M['satin_carbon'], coll, smooth=30)
    return hoods


def side_skirts(M, coll):
    x = np.linspace(.300, 2.245, 60)
    u = (x - x[0]) / (x[-1] - x[0])
    # moulded extension below the door
    y0 = np.array([B.on_side(v, .262)[1] for v in x])
    yo = .918 + .030 * u + .012 * np.sin(np.pi * u)
    yo = yo - .035 * (1 - S.step(0, .10, u))
    rows = [np.column_stack([x, y0 - .004, np.full(60, .286) + .014 * u]), np.column_stack([x, y0 + .010, np.full(60, .280) + .014 * u]),
            np.column_stack([x, yo - .040, .238 + .010 * u]), np.column_stack([x, yo - .012, .214 + .008 * u]),
            np.column_stack([x, yo - .008, .188 + 0 * u]), np.column_stack([x, y0 - .070, .180 + 0 * u])]
    v = np.vstack(rows)
    f = [(r * 60 + i, r * 60 + i + 1, (r + 1) * 60 + i + 1, (r + 1) * 60 + i) for r in range(5) for i in range(59)]
    ends = [tuple(r * 60 for r in range(6)), tuple(r * 60 + 59 for r in range(6))[::-1]]
    both('Side skirt', (v, [q[::-1] for q in f + ends]), M['paint'], coll, smooth=45)
    # carbon blade with an upswept rear winglet
    k = 60
    yb = yo + .034
    top = np.vstack([np.column_stack([x, y0 - .06]), np.column_stack([x, yb])[::-1]])
    n = len(top)
    v = np.vstack([np.column_stack([top, np.full(n, z)]) for z in (.170, .1785)])
    f = [tuple(range(n)), tuple(range(n, 2 * n))[::-1]] + [(i, n + i, n + (i + 1) % n, (i + 1) % n) for i in range(n)]
    both('Skirt blade', (v, f), M['carbon'], coll, smooth=30)
    fin = round_poly([(-.170, 0), (.085, 0), (.100, .112), (.030, .118)], [.004, .006, .014, .030])
    both('Skirt winglet', plate(fin, .0055, Matrix.Translation((2.130, .972, .176)) @ Matrix.Rotation(math.radians(-3), 4, 'Z')), M['carbon'], coll, smooth=30)
    fin = round_poly([(-.060, 0), (.120, 0), (.020, .070)], [.004, .006, .020])
    both('Skirt front fin', plate(fin, .0055, Matrix.Translation((.440, .925, .176))), M['carbon'], coll, smooth=30)


def rear_aero(M, coll):
    # diffuser tray rising to the rear, with fins and end plates
    x = np.linspace(2.965, 3.555, 30)
    z = .165 + .150 * ((x - x[0]) / (x[-1] - x[0])) ** 1.35
    y = np.linspace(-1, 1, 41)
    wd = np.interp(x, [2.965, 3.10, 3.555], [.46, .56, .545])
    v = np.array([(xx - .085 * abs(b) ** 2.4 * S.step(3.2, 3.55, xx), b * w, zz + .010 * abs(b) ** 6) for xx, zz, w in zip(x, z, wd) for b in y])
    f = [(i * 41 + j, i * 41 + j + 1, (i + 1) * 41 + j + 1, (i + 1) * 41 + j) for i in range(29) for j in range(40)]
    top = v + [0, 0, .007]
    n = len(v)
    rim = [i * 41 for i in range(30)] + [29 * 41 + j for j in range(1, 41)] + [i * 41 + 40 for i in range(28, -1, -1)] + list(range(39, 0, -1))
    ff = [q[::-1] for q in f] + [tuple(n + i for i in q) for q in f] + [(a, b, n + b, n + a) for a, b in zip(rim, rim[1:] + rim[:1])]
    obj('Diffuser', np.vstack([v, top]), ff, M['carbon'], coll, smooth=40)
    # closing panel between tray and bumper cut-out
    yy = np.linspace(-.545, .545, 50)
    xb = np.array([S.tail_x(np.array([abs(a)]), np.array([.36]))[0] for a in yy])
    v = np.vstack([np.column_stack([xb - .050, yy, np.full(50, .312)]), np.column_stack([xb - .030, yy, np.full(50, .392)])])
    obj('Diffuser surround', v, [(i, i + 1, 51 + i, 50 + i) for i in range(49)], M['black_plastic'], coll)
    prof = lambda h: round_poly([(2.985, .172), (3.250, .200), (3.480, .280), (3.545, .310), (3.555, .310 - h), (3.10, .172 - h * .55)],
                                [.004, .2, .2, .006, .022, .03])
    for yk, h in ((.165, .125), (.300, .120), (.430, .112)):
        for s in (1, -1):
            obj('Diffuser fin', *plate(prof(h), .0060, Matrix.Translation((-.012 * yk / .1, s * yk, 0))), M['carbon'], coll, smooth=30)
    for s in (1, -1):
        obj('Diffuser end plate', *plate(prof(.105) + [0, .006], .0060, Matrix.Translation((-.075, s * .548, 0))), M['carbon'], coll, smooth=30)
    # twin centre-exit titanium pipes with heat-tinted ends
    for s in (1, -1):
        t = [(.0001, -.20), (.0520, -.20), (.0530, .100), (.0555, .1075), (.0600, .1080), (.0615, .102), (.0600, -.05), (.050, -.24)]
        T = frame((3.522, s * .078, .298), (1, 0, .035))
        obj('Titanium tip', *xform(lathe(t, 72), T), M['burnt_titanium'], coll, smooth=35)
        obj('Tip rim', *xform(lathe([(.0555, .1078), (.0575, .1096), (.0602, .1082)], 72), T), M['titanium'], coll)
    p = smooth_path([(2.70, .10, .235), (2.95, .11, .250), (3.12, .09, .285), (3.32, .078, .295)])
    both('Tail pipe', tube(p, .034, 20, up=(0, 1, 0)), M['titanium'], coll)


def rear_wing(M, coll):
    """Two-element wing hung from swan-neck mounts, plus a ducktail lip."""
    span, xw, zw = .835, 3.480, 1.236
    sec = airfoil(34, .115)
    y = np.linspace(-span, span, 61)
    k = len(sec)

    def element(name, chord, x0, z0, pitch, mat):
        V = []
        for yy in y:
            u = abs(yy) / span
            tw = pitch + math.radians(3.0) * S.step(.35, .75, u)              # washout outside the mounts
            c, s_ = math.cos(tw), math.sin(tw)
            q = sec * chord
            V.append(np.column_stack([x0 + q[:, 0] * c + q[:, 1] * s_, np.full(k, yy), z0 - .016 * (1 - u ** 2) * 0 - .018 * S.step(.2, .75, u) * -1 - q[:, 0] * -s_ + q[:, 1] * c]))
        V = np.vstack(V)
        f = [(i * k + a, (i + 1) * k + a, (i + 1) * k + (a + 1) % k, i * k + (a + 1) % k) for i in range(60) for a in range(k)]
        f += [tuple(range(k)), tuple(60 * k + a for a in range(k))[::-1]]
        q = V[list(f[30 * k])]
        if np.cross(q[1] - q[0], q[2] - q[0]) @ (q.mean(0) - V[30 * k:31 * k].mean(0)) < 0:
            f = [g[::-1] for g in f]
        return obj(name, V, f, mat, coll, smooth=45)
    element('Kit wing main', .265, xw, zw, math.radians(7), M['carbon'])
    element('Kit wing flap', .098, xw + .172, zw + .052, math.radians(27), M['carbon'])
    e = np.array([(xw + .216, yy, zw + .0785 + .018 * S.step(.2, .75, abs(yy) / span)) for yy in y])
    obj('Wing gurney', *sweep(e, np.array([(-.0012, -.004), (.0012, -.004), (.0012, .014), (-.0012, .014)])), M['paint'], coll, smooth=30)
    end = round_poly([(-.150, -.058), (-.172, .024), (-.105, .088), (.190, .116), (.232, .046), (.196, -.086), (.02, -.100)],
                     [.022, .030, .045, .030, .026, .040, .09])
    for s in (1, -1):
        obj('Wing end plate', *plate(end, .0062, Matrix.Translation((xw + .02, s * (span + .003), zw + .012))), M['carbon'], coll, smooth=30)
        # red stripe on the outer face
        st = round_poly([(-.100, .072), (.186, .099), (.183, .087), (-.092, .061)], .003)
        obj('End plate stripe', *plate(st, .0012, Matrix.Translation((xw + .02, s * (span + .0068), zw + .012))), M['paint'], coll, smooth=30)
        # swan neck: rises from the hatch, arcs over and bolts to the top skin
        zb = B.on_top(3.255, .345)[2]
        neck = [(3.170, zb + .012), (3.222, zb + .125), (3.292, zw + .006), (3.352, zw + .050), (3.430, zw + .064), (3.505, zw + .044), (3.520, zw + .020),
                (3.428, zw + .020), (3.408, zw + .034), (3.376, zw + .026), (3.342, zw - .016), (3.302, zb + .125), (3.330, zb - .006)]
        out = spline([(a, b, 'c') if i in (0, 6, 7, 12) else (a, b) for i, (a, b) in enumerate(neck)], n=8)
        obj('Swan neck mount', *plate(out, .0105, Matrix.Translation((0, s * .345, 0))), M['black_satin'], coll, smooth=35)
        for hx, hz, hr in ((3.258, zb + .070, .018), (3.272, zb + .125, .013)):
            obj('Mount recess', *xform(lathe([(.0001, .0002), (hr * .8, .0002), (hr, .0012), (hr * 1.1, 0)], 28), frame((hx, s * .3504, hz), (0, s, 0), up=(1, 0, 0))), M['titanium'], coll)
        foot = xform(rbox((.190, .052, .012), .005, 3), Matrix.Translation((3.250, s * .345, zb + .004)) @ Matrix.Rotation(math.radians(17), 4, 'Y'))
        bolts = [xform(lathe([(.0001, .0060), (.0030, .0060), (.0036, .0078), (.0068, .0078), (.0076, .0055), (.0076, 0)], 16), frame((bx, s * (.345 + d), B.on_top(bx, .345 + d)[2] + .009), (.3, 0, 1), up=(1, 0, 0))) for bx in (3.185, 3.312) for d in (-.017, .017)]
        obj('Wing foot', *foot, M['black_satin'], coll)
        obj('Wing foot bolts', *merge(bolts), M['titanium'], coll, smooth=25)
    # carbon ducktail along the hatch edge
    yy = np.linspace(-.560, .560, 70)
    V = []
    for a in yy:
        w = max(1 - (abs(a) / .560) ** 6, .02)
        p = np.array([B.on_top(q, abs(a)) for q in (3.330, 3.385, 3.435)])
        xt = S.tail_x(np.array([abs(a)]), np.array([.90]))[0]
        V += [(p[0][0], a, p[0][2] + .0012), (p[1][0], a, p[1][2] + .011 * w), (p[2][0], a, p[2][2] + .032 * w), (xt + .022 * w - .004, a, .946 + .024 * w),
              (xt + .026 * w - .003, a, .938 + .024 * w), (xt - .010, a, .915), (p[2][0], a, p[2][2] - .004)]
    f = [(i * 7 + j, (i + 1) * 7 + j, (i + 1) * 7 + (j + 1) % 7, i * 7 + (j + 1) % 7) for i in range(69) for j in range(7)]
    f += [tuple(range(7)), tuple(69 * 7 + j for j in range(7))[::-1]]
    V = np.array(V)
    q = V[list(f[35 * 7 + 1])]
    if np.cross(q[1] - q[0], q[2] - q[0])[2] < 0:
        f = [g[::-1] for g in f]
    obj('Ducktail', V, f, M['carbon'], coll, smooth=40)
    # vortex fins along the back edge of the roof
    for a in np.linspace(-.36, .36, 7):
        p = B.on_top(1.965, abs(a))
        fin = round_poly([(-.055, 0), (.045, 0), (.040, .026), (.018, .028)], [.002, .003, .006, .012])
        obj('Roof fin', *plate(fin, .004, Matrix.Translation((1.965, a, p[2] - .002)) @ Matrix.Rotation(math.radians(5), 4, 'Y')), M['satin_carbon'], coll, smooth=30)


# ------------------------------------------------------------------- lights
def headlights(P, M, coll):
    """Two ringed projectors under a smoked lens, with a light blade that runs
    along the lower edge and hooks up into the tip."""
    lens, hl, _ = P['_headlight']
    d = hl.sd(lens.v)
    bk = bucket(lens, d, hl.a, .150, .016)
    for s, pc in (('R', bk), ('L', flip(bk))):
        piece_obj(f'Headlight housing {s}', pc, M['black_gloss'], coll)
    ax = np.array([-.80, .16, .50])
    ax /= np.linalg.norm(ax)
    for nm, (x, y), r in (('outer', (-.505, .668), .0520), ('inner', (-.622, .548), .0460)):
        c0 = B.on_top(x, y)
        F0 = np.array(frame(c0, ax))
        t = np.linspace(0, 2 * np.pi, 24, endpoint=False)
        rim = (np.stack([np.cos(t) * r * 1.25, 0 * t, np.sin(t) * r * 1.25], 1) @ F0[:3, :3].T) + c0
        c = c0 - ax * (max(S.F(*rim.T).max() * 1.05, 0) + .007)
        F = np.array(frame(c, ax))
        both(f'Projector shroud {nm}', xform(lathe([(r * .72, -.030), (r * .80, -.004), (r * .92, -.001), (r * .96, -.007), (r * 1.17, -.007), (r * 1.22, 0), (r * 1.27, -.004), (r * 1.27, -.07)], 72), F), M['black_satin'], coll, smooth=30)
        both(f'Light ring {nm}', xform(lathe([(r * .985, -.0065), (r * 1.00, -.0020), (r * 1.07, -.0005), (r * 1.13, -.0020), (r * 1.15, -.0065)], 72), F), M['led_white'], coll)
        dome = [(max(r * .70 * math.sin(a), .0002), -.028 + r * .46 * math.cos(a)) for a in np.linspace(0, np.pi / 2, 12)] + [(r * .70, -.034), (.0002, -.034)]
        both(f'Projector lens {nm}', xform(lathe(dome, 56), F), M['bulb_glass'], coll)
        both(f'Projector glow {nm}', xform(lathe([(.0002, -.0345), (r * .60, -.0345)], 40), F), M['led_soft'], coll)
        fins = [xform(rbox((.003, .012, r * .22), .0008, 1), F @ np.array(Matrix.Rotation(a, 4, 'Y') @ Matrix.Translation((0, -.012, r * .86)))) for a in np.linspace(0, 2 * np.pi, 24, endpoint=False)]
        both(f'Projector fins {nm}', merge(fins), M['titanium'], coll, smooth=30)

    # light blade: a line drawn just inside the lens outline, lifted on to the surface
    q = hl.poly
    c = q.mean(0)
    n = len(q)
    start, stop = int(n * .02), int(n * .640)
    line = q[start:stop + 1:3]
    tan = np.gradient(line, axis=0)
    nor = np.stack([-tan[:, 1], tan[:, 0]], 1)
    nor /= np.linalg.norm(nor, axis=1, keepdims=True)
    nor *= np.sign(((c - line) * nor).sum(1).mean())
    pts = []
    for g in line + nor * .0165:
        o = hl.c + hl.u * g[0] + hl.w * g[1] + hl.a * .6
        try:
            pts.append(B._root(o, -hl.a, 0, 1.1))
        except IndexError:
            pass
    pts = np.array(pts)
    pts = resample(pts, 80) - S.normal(resample(pts, 80)) * .0125
    taper = np.interp(np.linspace(0, 1, 80), [0, .12, .85, 1], [.35, 1, 1, .30])
    both('Light blade', tube(pts, .0043, 10, scale=taper), M['led_white'], coll)
    both('Light blade tray', tube(pts - hl.a * .0065, .0085, 10, scale=taper), M['black_satin'], coll)


    line = q[int(n * .700):int(n * .925) + 1:2]
    tan = np.gradient(line, axis=0)
    nor = np.stack([-tan[:, 1], tan[:, 0]], 1)
    nor /= np.linalg.norm(nor, axis=1, keepdims=True)
    nor *= np.sign(((c - line) * nor).sum(1).mean())
    pts = []
    for g in line + nor * .0150:
        try:
            pts.append(B._root(hl.c + hl.u * g[0] + hl.w * g[1] + hl.a * .6, -hl.a, 0, 1.1))
        except IndexError:
            pass
    if len(pts) > 8:
        pts = resample(np.array(pts), 120)
        pts = pts - S.normal(pts) * .0125
        both('Light dashes', merge([tube(pts[i:i + 8], .0026, 8) for i in range(0, 112, 12)]), M['led_white'], coll)
        both('Light dash tray', tube(pts - hl.a * .0050, .0056, 8), M['black_satin'], coll)


def taillights(P, M, coll):
    tl = P['_taillight'][0]
    d = sd_poly(tl.v[:, [1, 2]], B.TAIL)
    bk = bucket(tl, d, np.array([.97, .22, .06]), .050, .012)
    for s, pc in (('R', bk), ('L', flip(bk))):
        piece_obj(f'Tail lamp housing {s}', pc, M['black_gloss'], coll)
    for nm, y, z, r in (('outer', .716, .764, .0600), ('middle', .583, .768, .0600), ('inner', .461, .775, .0470)):
        c = B.on_rear(y, z)
        n = S.normal(c[None])[0] * [1, .8, .6]
        n /= np.linalg.norm(n)
        F = np.array(frame(c - n * .013, n))
        both(f'Tail ring {nm}', xform(lathe([(r * .80, -.006), (r * .82, .0005), (r * .90, .0022), (r * .98, .0005), (r * 1.0, -.006)], 80), F), M['led_red'], coll)
        both(f'Tail bezel {nm}', xform(lathe([(r * .72, -.022), (r * .77, -.004), (r * .80, -.006), (r * 1.0, -.006), (r * 1.05, -.001), (r * 1.10, -.012), (r * 1.10, -.03)], 72), F), M['black_satin'], coll, smooth=30)
        cells = []
        for ring, m in ((0, 1), (.24, 6), (.48, 12)):
            for i in range(m):
                a = 2 * np.pi * i / m
                cells.append(xform(lathe([(.0001, -.010), (r * .055, -.011), (r * .085, -.0135), (r * .10, -.018)], 12), F @ np.array(Matrix.Translation((r * ring * math.cos(a), 0, r * ring * math.sin(a))))))
        both(f'Tail cells {nm}', merge(cells), M['led_red_dim' if nm != 'inner' else 'lamp_amber'], coll)
        both(f'Tail disc {nm}', xform(lathe([(.0001, -.0185), (r * .74, -.0185)], 48), F), M['black_gloss'], coll)
    # red light bar joining both clusters, set in a smoked strip under the hatch
    yy = np.linspace(-.330, .330, 60)
    p = np.array([B.on_rear(abs(a), .787) * [1, 0, 1] + [0, a, 0] for a in yy])
    obj('Tail bar tray', *sweep(p, np.array([(-.004, -.0140), (.0028, -.0140), (.0028, .0140), (-.004, .0140)]) * [-1, 1]), M['black_gloss'], coll, smooth=30)
    obj('Tail light bar', *sweep(p + [.0030, 0, 0], np.array([(-.001, -.0028), (.0016, -.0028), (.0016, .0028), (-.001, .0028)]) * [-1, 1]), M['led_red'], coll, smooth=30)


def plate_and_scoop(P, M, coll):
    D.rear_openings(P, M, coll)
    # carbon blade standing in the side intake
    for i, x0 in enumerate((2.028, 2.062)):
        zz = np.linspace(.425, .625, 24)
        pth = np.array([[x0 + .012 * math.sin((z - .425) / .2 * math.pi), B.on_side(2.13, z)[1] - .012, z] for z in zz])
        both(f'Intake blade {i + 1}', sweep(pth, np.array([(-.0022, -.018), (.0022, -.018), (.0022, .018), (-.0022, .018)]), up=(0, 1, 0)), M['carbon'], coll, smooth=30)


def wells(M, coll):
    for nm, (cx, cz, r) in (('front', S.ARCH_F), ('rear', S.ARCH_R)):
        ang = np.linspace(math.radians(-24), math.radians(204), 70)
        R = r + B.ARCH_GROW[nm] + .010
        yi = .600 if nm == 'front' else .560
        out, inn = [], []
        for a in ang:
            x, z = cx + R * math.cos(a), cz + R * math.sin(a)
            out.append((x, B.on_side(x, max(z, float(S.Z_SILL(x)) + .05))[1] - .016, z))
            inn.append((x, yi, z))
        m = len(ang)
        v = np.array(out + inn + [(cx, yi, cz - .1)])
        f = [(i + 1, i, m + i, m + i + 1) for i in range(m - 1)] + [(m + i, 2 * m, m + i + 1) for i in range(m - 1)]
        both(f'Wheel well {nm}', (v, [q[::-1] for q in f]), M['liner'], coll, smooth=60)


def build(P, M, C):
    """Returns the parts that must move with the hood."""
    headlights(P, M, C['Lights'])
    taillights(P, M, C['Lights'])
    flares(M, C['Body'])
    front_aero(M, C['Trim'])
    hood_parts = openings(P, M, C['Trim'])
    side_skirts(M, C['Trim'])
    rear_aero(M, C['Trim'])
    rear_wing(M, C['Trim'])
    plate_and_scoop(P, M, C['Trim'])
    wells(M, C['Underbody'])
    D.underbody(M, C['Underbody'], kit=True)
    D.mirrors(M, C['Trim'], 'carbon')
    D.wipers(M, C['Trim'], jets=False)
    D.small_trim(P, M, C['Trim'])
    # quick-release pins at the hood corners
    for s in (1, -1):
        p = B.on_top(-.640, .385) * [1, s, 1]
        n = S.normal(np.abs(p)[None])[0] * [1, s, 1]
        F = np.array(frame(p, n, up=(1, 0, 0)))
        hood_parts.append(obj('Hood pin', *merge([xform(lathe([(.0001, .0040), (.0130, .0036), (.0165, .0010), (.0168, -.003)], 32), F), xform(lathe([(.0001, .0150), (.0034, .0145), (.0040, .0120), (.0040, .002)], 16), F)]), M['titanium'], C['Trim'], smooth=30))
        hood_parts.append(obj('Hood pin clip', *xform(tube(smooth_path([(-.020, .0095, -.003), (.018, .0095, -.003), (.024, .0095, 0), (.018, .0095, .003), (-.006, .0095, .003)]), .0011, 8, up=(0, 1, 0)), F), M['chrome'], C['Trim']))
    return hood_parts
