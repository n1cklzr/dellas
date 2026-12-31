"""19 inch deep-dish split-spoke wheels, wide tyres and big brakes for the kit."""
import math
import numpy as np
import bpy
from mathutils import Matrix
import wheels as W
from geo import obj, piece_obj, lathe, merge, xform, rbox, circle, sdf_mesh, sd_box, frame
from panels import Piece, clip, sd_poly, round_poly, edge_return

RIM = 19 * .0254 / 2                             # bead seat radius, .2413
FRONT = dict(width=.275, od=.6476, rim_w=10.0 * .0254, dish=.030, disc=.1900, y=.7960)
REAR = dict(width=.305, od=.6656, rim_w=11.5 * .0254, dish=.066, disc=.1800, y=.8210)


def face(y_lip, dish):
    """Five Y-shaped spokes: a polar height field with ten windows cut out."""
    nr, nt = 104, 480
    r = np.linspace(.004, .2235, nr)
    t = np.linspace(0, 2 * np.pi, nt, endpoint=False)
    Rr, Tt = np.meshgrid(r, t, indexing='ij')

    def split(R):                                # half angle between the two legs of a Y
        return .235 * np.clip((R - .092) / .110, 0, 1) ** .85

    def height(R, T):
        s = np.clip((R - .050) / .172, 0, 1)
        y = -dish - .024 + .024 * s ** 1.5 + .010 * np.clip((.075 - R) / .045, 0, 1)
        k = ((T / (2 * np.pi) * 5 + .5) % 1.0 - .5) * 2 * np.pi / 5
        w = np.abs(np.abs(k) - split(R)) * R     # distance from the nearest leg's centre line
        y = y - .0075 * np.clip(w / .016, 0, 1) ** 2 * np.clip((R - .07) / .03, 0, 1)
        hub = np.clip((.038 - R) / .004, 0, 1)
        return y - .006 * hub * hub * (3 - 2 * hub) + y_lip
    Y = height(Rr, Tt)
    e = 1e-4
    dr = (height(Rr + e, Tt) - height(Rr - e, Tt)) / (2 * e)
    dt = (height(Rr, Tt + e) - height(Rr, Tt - e)) / (2 * e) / Rr
    c, s = np.cos(Tt), np.sin(Tt)
    V = np.stack([Rr * c, Y, Rr * s], -1).reshape(-1, 3)
    N = np.stack([-dr * c + dt * s, np.ones_like(Y), -dr * s - dt * c], -1).reshape(-1, 3)
    N /= np.linalg.norm(N, axis=1, keepdims=True)
    f = [(i * nt + j, i * nt + (j + 1) % nt, (i + 1) * nt + (j + 1) % nt, (i + 1) * nt + j) for i in range(nr - 1) for j in range(nt)]
    pc = Piece(V, N, np.array(f))
    polar = lambda q, a: (q * math.cos(a), q * math.sin(a))
    for w in range(5):
        a = w * 2 * np.pi / 5
        # big window between neighbouring spokes
        m = a + np.pi / 5
        half = lambda q: np.pi / 5 - float(split(q)) - .0105 / q
        rs = (.092, .120, .160, .2125)
        pts = [polar(q, m - half(q)) for q in rs] + [polar(.2125, m + u * half(.2125)) for u in (-.5, 0, .5)] + [polar(q, m + half(q)) for q in rs[::-1]]
        pc = clip(pc, -sd_poly(pc.v[:, [0, 2]], round_poly(pts, [.010, .1, .2, .016, .5, .5, .5, .016, .2, .1, .010])), project=False)
        # small window inside the Y
        half = lambda q: max(float(split(q)) - .0095 / q, .006)
        rs = (.150, .180, .2125)
        pts = [polar(q, a - half(q)) for q in rs] + [polar(.2125, a)] + [polar(q, a + half(q)) for q in rs[::-1]]
        pc = clip(pc, -sd_poly(pc.v[:, [0, 2]], round_poly(pts, [.005, .2, .011, .5, .011, .2, .005])), project=False)
        d = np.hypot(pc.v[:, 0] - .0572 * math.cos(m), pc.v[:, 2] - .0572 * math.sin(m)) - .0135
        pc = clip(pc, -d, project=False)
    keep = lambda P: (np.hypot(P[:, 0], P[:, 2]) < .006) | (np.hypot(P[:, 0], P[:, 2]) > .2230)
    return edge_return(pc, .034, bevel=.0022, direction=(0, -1, 0), keep=keep)


def make(tag, spec, M, coll, front):
    spin = bpy.data.objects.new(f'Wheel {tag}', None)
    fixed = bpy.data.objects.new(f'Brake {tag}', None)
    for e in (spin, fixed):
        e.empty_display_size = .1
        coll.objects.link(e)
    h = spec['rim_w'] / 2 + .009
    lip, dish, b = h, spec['dish'], RIM
    # polished outer barrel: lip, dish wall and the step the spokes bolt to
    prof = [(b + .0135, lip - .010), (b + .0145, lip - .004), (b + .0130, lip), (b + .0070, lip + .0004), (b + .0035, lip - .0020),
            (b - .0040, lip - .0060), (b - .0085, lip - .0140), (b - .0120, lip - dish - .004), (b - .0200, lip - dish - .0060), (b - .0205, lip - dish - .020)]
    v, f = lathe(prof, 180)
    obj(f'Rim lip {tag}', v, f, M['chrome'], coll, smooth=30, parent=spin)
    prof = [(b + .0135, lip - .010), (b + .0020, lip - .013), (b - .002, lip - .040), (b - .018, lip - .075), (b - .018, -h + .075), (b - .003, -h + .040),
            (b + .002, -h + .013), (b + .0135, -h + .010), (b + .0135, -h), (b - .008, -h + .004), (b - .014, -h + .045), (b - .030, -h + .080), (b - .030, lip - dish - .045), (b - .0205, lip - dish - .020)]
    v, f = lathe(prof, 140)
    obj(f'Rim barrel {tag}', v, f, M['wheel_bronze'], coll, smooth=30, parent=spin)
    piece_obj(f'Spokes {tag}', face(lip, dish), M['wheel_bronze'], coll, parent=spin)
    bolt = lathe([(.0001, .0036), (.0016, .0036), (.0020, .0052), (.0036, .0052), (.0042, .0040), (.0042, 0)], 12)
    v, f = merge([xform(bolt, Matrix.Translation(((b - .0162) * math.cos(a), lip - dish - .0055, (b - .0162) * math.sin(a)))) for a in np.linspace(0, 2 * np.pi, 40, endpoint=False)])
    obj(f'Rim bolts {tag}', v, f, M['titanium'], coll, smooth=25, parent=spin)
    hy = lip - dish - .020
    v, f = lathe([(.0001, hy + .010), (.0225, hy + .010), (.0265, hy + .0075), (.0280, hy - .002), (.0280, hy - .02)], 56)
    obj(f'Centre cap {tag}', v, f, M['satin_carbon'], coll, smooth=30, parent=spin)
    v, f = lathe([(.0285, hy - .012), (.0300, hy - .0055), (.0350, hy - .0050), (.0362, hy - .012)], 56)
    obj(f'Cap ring {tag}', v, f, M['titanium'], coll, smooth=30, parent=spin)
    nuts = []
    for w in range(5):
        a = (w + .5) * 2 * np.pi / 5
        T = Matrix.Translation((.0572 * math.cos(a), hy - .022, .0572 * math.sin(a)))
        nuts += [xform(lathe([(.0001, .030), (.0050, .030), (.0066, .0285), (.0072, .020), (.0098, .018), (.0098, 0)], 6), T), xform(lathe([(.0132, 0), (.0001, 0)], 24), T)]
    v, f = merge(nuts)
    obj(f'Lug nuts {tag}', v, f, M['paint'], coll, smooth=30, parent=spin)
    # tyre: the stock tread cutter on a 19 inch bead
    W.tyre(spec['width'], spec['od'], 0, M['tyre'], coll, spin, tag, bead=b + .0006)
    size = f"{int(spec['width'] * 1000)}/30 ZR19"
    for a, t in ((90, size), (270, size), (0, 'SEMI SLICK'), (180, 'SEMI SLICK')):
        W.ring_text(t, .2790, W.tyre_section(spec['width'], spec['od'], 0, b + .0006), .0150, M['tyre_white'], coll, spin, f'Sidewall {tag} {a}', a)
    # drilled and slotted two-piece disc
    R = spec['disc']
    yd = lip - dish - .092
    nr, nt = 34, 360
    rr = np.linspace(.112, R, nr)
    tt = np.linspace(0, 2 * np.pi, nt, endpoint=False)
    A, T = np.meshgrid(rr, tt, indexing='ij')
    V = np.stack([A * np.cos(T), np.full_like(A, yd + .0165), A * np.sin(T)], -1).reshape(-1, 3)
    pc = Piece(V, np.tile([0, 1., 0], (len(V), 1)), np.array([(i * nt + j, i * nt + (j + 1) % nt, (i + 1) * nt + (j + 1) % nt, (i + 1) * nt + j) for i in range(nr - 1) for j in range(nt)]))
    holes = [(q, k * 2 * np.pi / 36 + i * .058) for i, q in enumerate(np.linspace(.124, R - .012, 5)) for k in range(36)]
    hx = np.array([(q * math.cos(a), q * math.sin(a)) for q, a in holes])
    d = np.min(np.linalg.norm(pc.v[:, None, [0, 2]] - hx[None], axis=2), 1) - .0031
    pc = clip(pc, -d, project=False)
    disc = edge_return(pc, .030, bevel=.0004, direction=(0, -1, 0))
    piece_obj(f'Brake disc {tag}', disc, M['disc'], coll, parent=spin)
    v, f = lathe([(.0001, yd + .050), (.080, yd + .050), (.088, yd + .044), (.092, yd + .018), (.1115, yd + .014), (.1125, yd + .002)], 96)
    obj(f'Disc hat {tag}', v, f, M['black_satin'], coll, smooth=30, parent=spin)
    v, f = merge([xform(lathe([(.0001, .0042), (.0042, .0040), (.0052, .0020), (.0052, 0)], 12), Matrix.Translation((.1035 * math.cos(a), yd + .0152, .1035 * math.sin(a)))) for a in np.linspace(0, 2 * np.pi, 12, endpoint=False)])
    obj(f'Disc bobbins {tag}', v, f, M['titanium'], coll, smooth=30, parent=spin)
    # six-piston (front) and four-piston (rear) monobloc calipers
    span, rin, rout, np_ = (.46, R - .066, R + .024, 3) if front else (.38, R - .058, R + .020, 2)
    sy = R * .93

    def cal(p):
        r_ = np.hypot(p[..., 0], p[..., 2])
        th = np.arctan2(p[..., 2], p[..., 0])
        yy = p[..., 1] - yd
        q = np.stack([r_ - (rin + rout) / 2, th * sy, yy], -1)
        taper = .010 * (np.abs(q[..., 1]) / (span * sy)) ** 2
        d = sd_box(q + np.stack([taper, 0 * taper, 0 * taper], -1), (0, 0, 0), ((rout - rin) / 2, span * sy, .062), .013)
        d = np.maximum(d, -sd_box(q, (-.026, 0, 0), ((rout - rin) / 2 + .006, 1, .0215), .003))
        for u in np.linspace(-.24, .24, 2):
            d = np.maximum(d, -sd_box(q, (.03, u * span * sy, 0), (.05, .019, .021), .005))
        for u in np.linspace(-.62, .62, np_):
            c = np.hypot(q[..., 0] + .004, q[..., 1] - u * span * sy) - (.0205 - .0018 * abs(u))
            d = np.minimum(d, np.maximum(c, np.abs(yy) - .0675) - .0015)
            d = np.maximum(d, -np.maximum(c + .0055, .0655 - np.abs(yy)))
        return d
    e = span + .12
    v, f, n = sdf_mesh(cal, (rin - .02, yd - .08, -R * e), (rout + .035, yd + .08, R * e), .0030)
    o = obj(f'Caliper {tag}', v, f, M['caliper_kit'], coll, normals=n, parent=fixed)
    o.rotation_euler = (0, 0 if front else -math.pi, 0)
    v, f = lathe([(.0001, yd + .01), (.060, yd + .01), (.070, yd - .02), (.055, yd - .10), (.0001, yd - .10)], 40)
    obj(f'Hub {tag}', v, f, M['iron'], coll, parent=fixed)
    return spin, fixed
