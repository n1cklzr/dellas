"""17 inch five-spoke wheels, directional tyres and vented brakes.
Local axes: Y is the axle, +Y faces outward; the wheel turns about the origin,
which sits on the tyre's centre plane."""
import math
import numpy as np
import bpy
from mathutils import Matrix
from geo import (obj, piece_obj, lathe, merge, xform, rbox, circle, sweep, smooth_path, sdf_mesh, sd_box, frame)
from panels import Piece, clip, sd_poly, round_poly, edge_return, spline

RIM_R = .2159


def wheel_face(y_lip):
    """Spoked face: a polar height field with five windows clipped out."""
    nr, nt = 92, 400
    r = np.linspace(.004, .2075, nr)
    t = np.linspace(0, 2 * np.pi, nt, endpoint=False)
    Rr, Tt = np.meshgrid(r, t, indexing='ij')

    def height(R, T):
        s = np.clip((R - .060) / .145, 0, 1)
        y = -.034 + .026 * s**1.55
        k = (T / (2 * np.pi) * 5) % 1.0
        a = np.minimum(k, 1 - k) * 2 * np.pi / 5              # angle from the spoke axis
        w = np.abs(np.sin(a)) * R
        y = y - 3.6 * np.minimum(w, .055)**2 * np.clip((R - .05) / .05, 0, 1)
        y = y + .0032 * np.exp(-(w / .0085)**2) * np.clip((R - .085) / .03, 0, 1) * np.clip((.200 - R) / .02, 0, 1)
        hub = np.clip((.043 - R) / .006, 0, 1)
        return y + .003 * hub * hub * (3 - 2 * hub) + y_lip
    Y = height(Rr, Tt)
    e = 1e-4
    dr = (height(Rr + e, Tt) - height(Rr - e, Tt)) / (2 * e)
    dt = (height(Rr, Tt + e) - height(Rr, Tt - e)) / (2 * e) / Rr
    c, s = np.cos(Tt), np.sin(Tt)
    V = np.stack([Rr * c, Y, Rr * s], -1).reshape(-1, 3)
    N = np.stack([-dr * c + dt * s, np.ones_like(Y), -dr * s - dt * c], -1).reshape(-1, 3)
    N /= np.linalg.norm(N, axis=1, keepdims=True)
    f = []
    for i in range(nr - 1):
        for j in range(nt):
            k = (j + 1) % nt
            f.append((i * nt + j, i * nt + k, (i + 1) * nt + k, (i + 1) * nt + j))
    pc = Piece(V, N, np.array(f))
    # windows
    for w in range(5):
        c0 = (w + .5) * 2 * np.pi / 5
        outer = [(.1925 * math.cos(a), .1925 * math.sin(a)) for a in np.linspace(-.415, .415, 7)]
        poly = round_poly([(.090, -.020), *outer, (.090, .020)], [.016, .024, .3, .3, .3, .3, .3, .024, .016])
        C, S = math.cos(c0), math.sin(c0)
        poly = poly @ np.array([[C, S], [-S, C]])
        pc = clip(pc, -(sd_poly(pc.v[:, [0, 2]], poly)), project=False)
    # lug bores
    for w in range(5):
        a = w * 2 * np.pi / 5
        d = np.hypot(pc.v[:, 0] - .0572 * math.cos(a), pc.v[:, 2] - .0572 * math.sin(a)) - .0125
        pc = clip(pc, -d, project=False)
    keep = lambda P: (np.hypot(P[:, 0], P[:, 2]) < .006) | (np.hypot(P[:, 0], P[:, 2]) > .2070)
    return edge_return(pc, .040, bevel=.0028, direction=(0, -1, 0), keep=keep)


def tyre_section(w, od, y0, bead=None):
    """Outer profile (r, y) from inner bead to outer bead."""
    h, R = w / 2, od / 2
    half = [(.2165, -.090), (.2250, -.1035), (.2350, -.1110), (.2550, -h), (.2780, -h * .985), (.2980, -h * .945),
            (R - .0125, -h * .885), (R - .0040, -h * .80), (R - .0012, -h * .62), (R, -h * .30), (R, 0)]
    if bead:                                     # same shape on another rim size
        side = R - bead
        half[:6] = [(bead, -.090), (bead + .0070, -.1035), (bead + .0150, -.1110), (bead + side * .36, -h),
                    (bead + side * .58, -h * .99), (bead + side * .78, -h * .955)]
    half = [(r, max(y, -h) if i > 1 else y * (w / .235)) for i, (r, y) in enumerate(half)]
    pts = half + [(r, -y) for r, y in half[-2::-1]]
    c = spline(pts, closed=False, n=5)
    return np.array([(r, y + y0) for r, y in c])


def tyre(w, od, y0, mat, coll, parent, tag, bead=None):
    """Carcass at groove depth plus separate tread blocks, 60 pitches round."""
    sec = tyre_section(w, od, y0, bead)
    depth, half = .0075, w * .435
    low = sec.copy()
    m = np.abs(sec[:, 1] - y0) < half
    low[m, 0] -= depth * np.clip((half - np.abs(sec[m, 1] - y0)) / .004, 0, 1)
    v, f = lathe(low, 180)
    # scuff rings on the sidewall
    obj('Tyre ' + tag, v, f, mat, coll, smooth=50, parent=parent)
    R, n = od / 2, 60
    pitch = 2 * np.pi * R / n
    ns, nt = 13, 86
    s, t = np.linspace(0, pitch, ns), np.linspace(-half, half, nt)
    Sg, Tg = np.meshgrid(s, t, indexing='ij')
    V = np.stack([Sg, Tg, 0 * Sg], -1).reshape(-1, 3)
    F = np.array([(i * nt + j, (i + 1) * nt + j, (i + 1) * nt + j + 1, i * nt + j + 1)
                  for i in range(ns - 1) for j in range(nt - 1)])
    pc = Piece(V, np.tile([0, 0, 1.], (len(V), 1)), F)
    for c0, g in ((0, .0042), (w * .155, .0050), (-w * .155, .0050), (w * .300, .0042), (-w * .300, .0042)):
        pc = clip(pc, g - np.abs(pc.v[:, 1] - c0), project=False)
    a = np.abs(pc.v[:, 1])
    lag = np.where(a < w * .155, a * .35, w * .155 * .35 + (a - w * .155) * .95)
    k = ((pc.v[:, 0] - lag) / pitch) % 1.0
    g = np.where(a < w * .155, .0013, .0023)
    pc = clip(pc, g - np.abs(k - .5) * pitch, project=False)
    keep = lambda P: (P[:, 0] < 1e-6) | (P[:, 0] > pitch - 1e-6)
    pc = edge_return(pc, depth + .001, bevel=.0006, keep=keep)
    # wrap the flat patch on to the crown
    prof = lambda y: np.interp(y, sec[:, 1] - y0, sec[:, 0]) if sec[0, 1] < sec[-1, 1] else np.interp(-y, y0 - sec[:, 1], sec[:, 0])
    y = pc.v[:, 1]
    rr = prof(y) + pc.v[:, 2]
    sl = (prof(y + .002) - prof(y - .002)) / .004
    VV, NN, FF = [], [], []
    for i in range(n):
        th = pc.v[:, 0] / R + i * 2 * np.pi / n
        c_, s_ = np.cos(th), np.sin(th)
        VV.append(np.stack([rr * c_, y + y0, rr * s_], -1))
        nr, nth, ny = pc.n[:, 2], pc.n[:, 0], pc.n[:, 1] - sl * pc.n[:, 2]
        NN.append(np.stack([nr * c_ - nth * s_, ny, nr * s_ + nth * c_], -1))
        FF.append(np.where(pc.f >= 0, pc.f + i * len(pc.v), -1))
    N = np.vstack(NN)
    N /= np.linalg.norm(N, axis=1, keepdims=True)
    return piece_obj('Tread ' + tag, Piece(np.vstack(VV), N, np.vstack(FF)), mat, coll, parent=parent)


def ring_text(text, r, sec, size, mat, coll, parent, name, start=90):
    """Raised lettering bent round the tyre and standing on its sidewall (sec: r, y)."""
    cu = bpy.data.curves.new(name, 'FONT')
    cu.body, cu.size, cu.extrude, cu.align_x = text, size, .0006, 'CENTER'
    cu.space_character = 1.15
    o = bpy.data.objects.new(name, cu)
    bpy.context.scene.collection.objects.link(o)
    dg = bpy.context.evaluated_depsgraph_get()
    me = bpy.data.meshes.new_from_object(o.evaluated_get(dg))
    bpy.data.objects.remove(o)
    v = np.array([p.co for p in me.vertices])
    a = math.radians(start) + v[:, 0] / r
    rr = r + v[:, 1]
    wall = sec[sec[:, 1] > .42 * np.ptp(sec[:, 1])]
    wall = wall[np.argsort(wall[:, 0])]
    y = np.interp(rr, wall[:, 0], wall[:, 1]) + v[:, 2] + .0002
    q = np.stack([rr * np.cos(a), y, rr * np.sin(a)], -1)
    return obj(name, q, [tuple(p.vertices) for p in me.polygons], mat, coll, smooth=30, parent=parent)


def make(tag, spec, rim_w, M, coll, disc_r, big):
    """One corner. Returns (spinning empty, fixed empty)."""
    spin = bpy.data.objects.new(f'Wheel {tag}', None)
    fixed = bpy.data.objects.new(f'Brake {tag}', None)
    for e in (spin, fixed):
        e.empty_display_size = .1
        coll.objects.link(e)
    h = rim_w / 2 + .010
    lip = h
    # rim barrel, from the lip inwards and back along the inside
    prof = [(.2070, lip - .0085), (.2120, lip - .0060), (.2150, lip - .0015), (.2195, lip), (.2280, lip - .0005),
            (.2292, lip - .0040), (.2285, lip - .0085), (.2190, lip - .0120), (.2160, lip - .030), (.2130, lip - .046),
            (.1990, lip - .066), (.1985, -h + .070), (.2140, -h + .045), (.2165, -h + .014), (.2285, -h + .008),
            (.2292, -h + .002), (.2280, -h), (.2210, -h + .001), (.2060, -h + .018), (.2030, -h + .040),
            (.1900, -h + .066), (.1900, lip - .070), (.2040, lip - .045), (.2060, lip - .020)]
    v, f = lathe(prof, 160, closed=True)
    obj(f'Rim {tag}', v, f, M['alloy'], coll, smooth=28, parent=spin)
    piece_obj(f'Spokes {tag}', wheel_face(lip), M['alloy'], coll, parent=spin)
    # centre cap, lug nuts in their bores, valve
    v, f = lathe([(.0001, lip - .0265), (.020, lip - .0268), (.0275, lip - .0282), (.0295, lip - .0315), (.0295, lip - .040)], 64)
    obj(f'Centre cap {tag}', v, f, M['alloy_dark'], coll, smooth=30, parent=spin)
    parts = []
    for w in range(5):
        a = w * 2 * np.pi / 5
        nut = lathe([(.0001, 0), (.0060, -.0003), (.0088, -.003), (.0098, -.006), (.0098, -.030)], 6)
        base = lathe([(.0122, -.030), (.0001, -.030)], 24)
        parts += [xform(p, Matrix.Translation((.0572 * math.cos(a), lip - .040, .0572 * math.sin(a)))) for p in (nut, base)]
    v, f = merge(parts)
    obj(f'Lug nuts {tag}', v, f, M['chrome'], coll, smooth=30, parent=spin)
    v, f = lathe([(.0001, .034), (.0032, .034), (.0036, .030), (.0036, .022), (.0026, .021), (.0026, 0)], 14)
    v, f = xform((v, f), frame((.196 * math.cos(.63), lip - .016, .196 * math.sin(.63)), (-math.cos(.63) * .8, .7, -math.sin(.63) * .8)))
    obj(f'Valve {tag}', v, f, M['rubber'], coll, parent=spin)
    # tyre
    tyre(spec['width'], spec['od'], 0, M['tyre'], coll, spin, tag)
    size = f"{int(spec['width'] * 1000)}/{'45' if big else '40'} ZR17"
    y = spec['width'] / 2 + .0003
    for a, t in ((90, size), (270, size), (0, 'DIRECTIONAL'), (180, 'STEEL BELTED RADIAL')):
        ring_text(t, .2600, tyre_section(spec['width'], spec['od'], 0), .0145, M['tyre_text'], coll, spin, f'Sidewall {tag} {a}', a)
    for r0 in (.2465, .2905):
        c = circle(.0009, 6) + [r0, y - (.0008 if r0 < .27 else .0040)]
        v, f = lathe(c, 160, closed=True)
        obj(f'Sidewall ring {tag} {r0}', v, f, M['tyre'], coll, parent=spin)
    # vented disc: two rotors, vanes, hat
    yd = lip - .118
    parts = [lathe([(.086, yd + s * .0155), (disc_r, yd + s * .0155), (disc_r, yd + s * .0085), (.086, yd + s * .0085)], 128, closed=True) for s in (1, -1)]
    van = rbox((disc_r - .092, .0172, .0035), .001, 1)
    for i in range(44):
        a = i * 2 * np.pi / 44
        parts.append(xform(van, Matrix.Rotation(-a, 4, 'Y') @ Matrix.Translation(((disc_r + .088) / 2, yd, 0)) @ Matrix.Rotation(.25, 4, 'Y')))
    v, f = merge(parts)
    obj(f'Brake disc {tag}', v, f, M['disc'], coll, smooth=30, parent=spin)
    v, f = lathe([(.0001, yd + .052), (.074, yd + .052), (.080, yd + .046), (.082, yd + .016), (.090, yd + .0157)], 96)
    obj(f'Disc hat {tag}', v, f, M['iron'], coll, smooth=30, parent=spin)
    # caliper wraps the rear edge of the front discs, the front edge of the rear ones
    ang = 0 if big else math.pi
    span, rin, rout = (.50, disc_r - .062, disc_r + .020) if big else (.40, disc_r - .050, disc_r + .018)

    def cal(p):
        r = np.hypot(p[..., 0], p[..., 2])
        th = np.arctan2(p[..., 2], p[..., 0])
        yy = p[..., 1] - yd
        q = np.stack([r - (rin + rout) / 2, th * disc_r * .93, yy], -1)
        d = sd_box(q, (0, 0, 0), ((rout - rin) / 2, span * disc_r * .93, .056), .014)
        slot = sd_box(q, (-.024, 0, 0), ((rout - rin) / 2 + .006, 1, .0205), .003)
        d = np.maximum(d, -slot)
        win = sd_box(q, (.03, 0, 0), (.05, .034, .018), .006)
        d = np.maximum(d, -win)
        for u in ((-.5, .5) if not big else (-.55, .55)):
            c = np.hypot(q[..., 0] + .006, q[..., 1] - u * span * disc_r * .93) - (.020 if big else .017)
            d = np.minimum(d, np.maximum(c, np.abs(yy) - .0625) - .002)
            d = np.maximum(d, -np.maximum(c + .010, .058 - np.abs(yy)))
        return d
    e = span + .12
    v, f, n = sdf_mesh(cal, (rin - .02, yd - .075, -disc_r * e), (rout + .03, yd + .075, disc_r * e), .0032)
    o = obj(f'Caliper {tag}', v, f, M['caliper'], coll, normals=n, parent=fixed)
    o.rotation_euler = (0, -ang, 0)
    # hub carrier and damper, seen through the spokes
    v, f = merge([lathe([(.0001, yd + .01), (.060, yd + .01), (.070, yd - .02), (.055, yd - .10), (.0001, yd - .10)], 40)])
    obj(f'Hub {tag}', v, f, M['iron'], coll, parent=fixed)
    return spin, fixed
