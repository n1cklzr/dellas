"""Cabin of the wide-body version: bucket seats, race wheel, roll cage,
harnesses and extra gauges."""
import math
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.spatial import cKDTree
from mathutils import Matrix
from panels import Piece, clip
from geo import obj, piece_obj, lathe, merge, xform, frame, rbox, tube, sweep, smooth_path, resample, sdf_mesh
from surface import smin, smax
from interior import DY

_mesh = {}

# seat centre line in side view, lip of the cushion to the top of the head rest
_P = np.array([(1.215, .462), (1.275, .462), (1.450, .402), (1.630, .372), (1.740, .415), (1.795, .550), (1.858, .750), (1.920, .930), (1.960, 1.060), (1.975, 1.130)])
_s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(_P, axis=0), axis=1))]
CURVE = CubicSpline(_s, _P)
U = np.linspace(0, _s[-1], 500)
LINE = CURVE(U)
_t = np.gradient(LINE, axis=0)
_t /= np.linalg.norm(_t, axis=1, keepdims=True)
NRM = np.stack([-_t[:, 1], _t[:, 0]], 1)          # toward the occupant
ARC = np.r_[0, np.cumsum(np.linalg.norm(np.diff(LINE, axis=0), axis=1))]
TREE = cKDTree(LINE)
L = ARC[-1]


def at_height(z):                                 # arc length where the back rest reaches height z
    k = len(ARC) // 2
    return float(np.interp(z, LINE[k:, 1], ARC[k:]))


SH = at_height(.925)                              # harness slots


def _table(xs, ys, blur=.022):
    """Smoothed profile along the seat with its slope."""
    g = np.linspace(-.1, L + .1, 900)
    y = np.interp(g, xs, ys)
    k = np.exp(-.5 * (np.arange(-90, 91) * (g[1] - g[0]) / blur) ** 2)
    y = np.convolve(np.pad(y, 90, mode='edge'), k / k.sum(), 'valid')
    return g, y, np.gradient(y, g)


# half width, and how far the side walls stand up
_W = _table([0, .10, .42, .56, .75, SH - .07, SH, SH + .11, L], [.205, .235, .240, .232, .220, .256, .250, .160, .135])
_H = _table([0, .10, .35, .50, .70, SH - .06, SH + .02, SH + .12, L], [.015, .070, .115, .135, .115, .110, .085, .060, .045])


def width(t):
    return np.interp(t, _W[0], _W[1])


def wall(t):
    return np.interp(t, _H[0], _H[1])


def curl(a, t):
    return wall(t) * np.clip(a / width(t), 0, 1.15) ** 4.5


def seat_point(t, a, lift):
    """World x, z at arc length t, lateral offset a and height above the shell."""
    x, z = (np.interp(t, ARC, LINE[:, i]) for i in (0, 1))
    n = np.array([np.interp(t, ARC, NRM[:, i]) for i in (0, 1)])
    n /= np.linalg.norm(n)
    h = float(curl(abs(a), t)) + lift
    return np.array([x + n[0] * h, a, z + n[1] * h])


def _coords(p):
    """Arc length along the seat and height above the shell, by exact projection."""
    q = p[..., [0, 2]].reshape(-1, 2)
    _, i = TREE.query(q)
    u, du = U[i], U[1]
    for _ in range(2):                            # Newton steps from the nearest sample
        c1, r = CURVE(u, 1), q - CURVE(u)
        g = (r * c1).sum(1) / np.maximum((c1 ** 2).sum(1) - (r * CURVE(u, 2)).sum(1), .15)
        u = np.clip(u + np.clip(g, -du, du), 0, U[-1])
    c1 = CURVE(u, 1)
    c1 /= np.linalg.norm(c1, axis=1, keepdims=True)
    r = q - CURVE(u)
    n = c1[:, 0] * r[:, 1] - c1[:, 1] * r[:, 0]
    over = np.where((u <= 0) | (u >= U[-1]), (r * c1).sum(1), 0)
    sh = p.shape[:-1]
    return (np.interp(u, U, ARC) + over).reshape(sh), n.reshape(sh)


def shell_sheet():
    """The moulded shell: two faces 12 mm apart, a rolled rim and slot grommets."""
    t = L * (1 - np.cos(np.linspace(0, np.pi, 210))) / 2
    u = np.sin(np.linspace(-np.pi / 2, np.pi / 2, 101)) * .55 + np.linspace(-1, 1, 101) * .45

    def half(q):                                  # width with rounded ends
        k = np.clip(np.minimum(q, L - q) / .055, 0, 1)
        return width(q) * (.72 + .28 * np.sqrt(np.maximum(1 - (1 - k) ** 2, 0)))

    def lift(q, y):
        x, z = (np.interp(q, ARC, LINE[:, i]) for i in (0, 1))
        n = np.stack([np.interp(q, ARC, NRM[:, i]) for i in (0, 1)], -1)
        h = curl(np.abs(y), q)
        return np.stack([x + n[..., 0] * h, y, z + n[..., 1] * h], -1)
    T, Uu = np.meshgrid(t, u, indexing='ij')
    Y = Uu * half(T)
    P = lift(T, Y)
    N = np.cross(np.gradient(P, axis=1), np.gradient(P, axis=0))
    N /= np.maximum(np.linalg.norm(N, axis=2, keepdims=True), 1e-12)
    if N[60, 50, 2] < 0:
        N = -N
    m, k = T.shape
    f = np.array([(i * k + j, i * k + j + 1, (i + 1) * k + j + 1, (i + 1) * k + j) for i in range(m - 1) for j in range(k - 1)])
    q = P.reshape(-1, 3)[f[60 * (k - 1) + 50]]
    if np.cross(q[1] - q[0], q[2] - q[0]) @ N[60, 50] < 0:
        f = f[:, ::-1]                            # wind the faces the way the normals point
    d = .0175 - np.hypot((np.abs(Y) - .082) / 1.9, T - SH).ravel()
    faces = []
    for sg in (1, -1):
        pc = Piece(P.reshape(-1, 3) + sg * .006 * N.reshape(-1, 3), sg * N.reshape(-1, 3), f if sg > 0 else f[:, ::-1])
        faces.append(clip(pc, d, project=False))
    edge = np.vstack([P[:, 0], P[-1, 1:-1], P[::-1, -1], P[0, 1:-1][::-1]])
    edge = resample(np.vstack([edge, edge[:1]]), 420)[:-1]
    trim = [tube(edge, .0095, 14, closed=True, up=(.3, .2, 1))]
    g = np.linspace(0, 2 * np.pi, 48, endpoint=False)
    trim += [tube(lift(SH + .0178 * np.sin(g), c + 1.9 * .0178 * np.cos(g)), .0082, 12, closed=True, up=(-1, 0, .3)) for c in (.082, -.082)]
    return faces, merge(trim)


def seat(M, coll, cy, name):
    def common(p):
        t, n = _coords(p)
        a = np.abs(p[..., 1])
        w = width(t)
        h = curl(a, t)
        sa = 4.5 * wall(t) / w * np.clip(a / w, 0, 1.15) ** 3.5
        st = h * (np.interp(t, _H[0], _H[2]) / wall(t) - 4.5 * np.interp(t, _W[0], _W[2]) / w)
        # e: distance past the side edge, measured along the wall
        return t, a, (a - w) * np.sqrt(1 + sa ** 2) / np.sqrt(1 + np.interp(t, _W[0], _W[2]) ** 2), (n - h) / np.sqrt(1 + sa ** 2 + st ** 2)

    def pads(p):
        t, a, e, m = common(p)
        w = width(t)
        thick = .034 - .012 * np.clip(a / w, 0, 1) ** 4
        d = smax(np.abs(m - thick / 2 - .004) - thick / 2, a - (w - .022), .016)
        seg = np.minimum.reduce([np.abs(t - c) - h for c, h in ((.235, .205), (.640, .150), ((.80 + SH - .055) / 2, (SH - .855) / 2), ((SH + .055 + L) / 2 + .01, (L - SH - .055) / 2 - .030))])
        d = smax(d, seg, .014)
        seam = np.exp(-((a - .118) / .0055) ** 2)
        flute = np.exp(-((((t / .052) % 1) - .5) * .052 / .0050) ** 2) * (a < .114)
        return d + .0042 * seam + .0026 * flute
    lo, hi = (1.17, -.30, .30), (2.03, .30, 1.19)
    if not _mesh:                                 # both seats share one shape
        _mesh.update(shell=shell_sheet(), pads=sdf_mesh(pads, lo, hi, .0062))
    faces, (v, f) = _mesh['shell']
    for part, nm in zip(faces, (' shell', ' shell back')):
        piece_obj(name + nm, Piece(part.v + [0, cy, 0], part.n, part.f), M['carbon' if nm.endswith('back') else 'satin_carbon'], coll)
    obj(name + ' trim', np.asarray(v) + [0, cy, 0], f, M['black_satin'], coll)
    v, f, n = _mesh['pads']
    pc, d = Piece(v, n, np.array(f)), np.abs(v[:, 1]) - .117
    red, black = clip(pc, d, project=False), clip(pc, -d, project=False)
    for part, mat in ((red, 'suede_red'), (black, 'suede')):
        piece_obj(name + ' pads ' + ('centre' if mat == 'suede_red' else 'sides'), Piece(part.v + [0, cy, 0], part.n, part.f), M[mat], coll)
    side = []
    for s in (1, -1):                             # side mounts on the rails
        side.append(xform(rbox((.420, .006, .110), .002, 2), Matrix.Translation((1.480, cy + s * .252, .345))))
        side.append(xform(rbox((.520, .035, .030), .006, 2), Matrix.Translation((1.480, cy + s * .240, .285))))
        side += [xform(lathe([(.0001, .006), (.0055, .006), (.0065, 0)], 16), frame((x, cy + s * .255, .375), (0, s, 0), up=(1, 0, 0))) for x in (1.36, 1.60)]
    obj(name + ' mounts', *merge(side), M['black_satin'], coll, smooth=30)
    # four-point harness lying on the seat
    web = np.array([(-.0240, -.0011), (.0240, -.0011), (.0240, .0011), (-.0240, .0011)])

    def strap(pt, across):                        # flat webbing that never twists about its path
        q = smooth_path([tuple(np.array(k) + [0, cy, 0]) for k in pt], 8)
        return sweep(q, web, up=np.cross(np.gradient(q, axis=0), across))
    straps = []
    tb = .400                                     # buckle position on the cushion
    for s in (1, -1):
        pt = [(2.050, s * .080, .806), (1.985, s * .082, .880), seat_point(SH, s * .083, -.004), seat_point(SH - .035, s * .084, .046)]
        pt += [seat_point(u, s * (.084 - .050 * max(0, (SH - u) / (SH - tb)) ** 3), .046) for u in np.linspace(SH - .10, tb + .035, 9)]
        straps.append(strap(pt, (0, 1, 0)))
        pt = [(1.665, s * .262, .330), (1.655, s * .258, .430)] + [seat_point(u, s * a, h) for u, a, h in ((.445, .232, .016), (.440, .190, .040), (.430, .130, .046), (.410, .060, .047), (tb, .022, .047))]
        straps.append(strap(pt, (1, 0, -.20)))
    obj(name + ' harness', *merge(straps), M['harness'], coll, smooth=30)
    b = seat_point(tb, 0, .052) + [0, cy, 0]
    F = frame(b, (-.10, 0, 1), up=(0, 1, 0))
    obj(name + ' buckle', *xform(merge([lathe([(.0001, .012), (.014, .012), (.017, .009), (.026, .008), (.029, .004), (.029, -.005)], 40)] + [xform(rbox((.030, .004, .044), .0015, 1), Matrix.Rotation(q, 4, 'Y') @ Matrix.Translation((0, -.001, .040))) for q in (.5, -.5, 1.75, -1.75)]), F), M['chrome_dark'], coll, smooth=30)


def race_wheel(M, coll):
    TT = np.array(Matrix.Translation((1.205, DY, .775)) @ Matrix.Rotation(math.radians(-24), 4, 'Y'))
    R3 = TT[:3, :3].T

    def outline(p):                               # flat-bottomed ring in the wheel plane
        return smax(np.hypot(p[..., 1], p[..., 2]) - .170, -p[..., 2] - .138, .05)

    def rim(p):
        th = np.arctan2(p[..., 2], p[..., 1])
        grip = .0152 + .0030 * (np.exp(-((th - .70) / .20) ** 2) + np.exp(-((th - 2.44) / .20) ** 2))
        d = np.hypot(outline(p), p[..., 0] * 1.05) - grip
        return d + .0008 * np.exp(-((p[..., 0] - .0125) / .0018) ** 2)
    v, f, n = sdf_mesh(rim, (-.024, -.196, -.165), (.024, .196, .196), .0032)
    vv, ff = xform((v, f), TT)
    o = obj('Race wheel rim', vv, ff, M['suede'], coll, normals=n @ R3)
    o.data.materials.append(M['harness'])
    c = v[f].mean(1)
    o.data.polygons.foreach_set('material_index', ((np.abs(c[:, 1]) < .011) & (c[:, 2] > 0)).astype(np.int32))

    def spokes(p):
        y, z = p[..., 1], p[..., 2]
        r = np.hypot(y, z)
        d = r - .046
        for t in (.12, math.pi - .12, -math.pi / 2):
            u, w = y * math.cos(t) + z * math.sin(t), -y * math.sin(t) + z * math.cos(t)
            half = .0185 + .012 * np.clip((.07 - u) / .04, 0, 1) + .008 * np.clip((u - .14) / .03, 0, 1)
            s = smax(np.abs(w) - half, -u, .004)
            for hu, hr in ((.074, .0100), (.101, .0090), (.126, .0078)):
                s = np.maximum(s, hr - np.hypot(u - hu, w))
            d = smin(d, s, .010)
        d = np.maximum(d, outline(p) + .004)
        x = p[..., 0] + .034 - .030 * np.clip((r - .05) / .12, 0, 1) ** 1.5
        return smax(d, np.abs(x) - .0024, .0010)
    v, f, n = sdf_mesh(spokes, (-.042, -.176, -.150), (.004, .176, .060), .0022)
    vv, ff = xform((v, f), TT)
    obj('Race wheel spokes', vv, ff, M['black_satin'], coll, normals=n @ R3)
    F = TT @ np.array(frame((-.032, 0, 0), (1, 0, 0)))
    obj('Horn ring', *xform(lathe([(.0230, .001), (.0235, .012), (.0290, .012), (.0310, .004), (.0410, .003), (.0420, 0)], 64), F), M['titanium'], coll, smooth=30)
    obj('Horn button', *xform(lathe([(.0001, .0135), (.0140, .0130), (.0205, .0105), (.0225, .004)], 48), F), M['harness'], coll)
    obj('Wheel bolts', *xform(merge([xform(lathe([(.0001, .0055), (.0020, .0055), (.0024, .0070), (.0040, .0070), (.0046, .0035)], 14), Matrix.Translation((.036 * math.cos(a), 0, .036 * math.sin(a)))) for a in np.linspace(0, 2 * np.pi, 6, endpoint=False)]), F), M['chrome'], coll, smooth=25)
    for s in (1, -1):
        pod = xform(rbox((.012, .024, .034), .004, 3), TT @ np.array(Matrix.Translation((-.006, s * .143, .052))))
        obj('Wheel button pod', *pod, M['black_plastic'], coll)
        for z, m in ((.043, 'harness'), (.061, 'caliper_kit')):
            obj('Wheel button', *xform(lathe([(.0001, .0040), (.0045, .0036), (.0055, 0)], 20), TT @ np.array(frame((0, s * .143, z), (1, 0, 0)))), M[m], coll)
    # quick-release boss between wheel and column
    obj('Quick release', *xform(lathe([(.030, 0), (.030, -.012), (.036, -.013), (.036, -.024), (.028, -.026), (.028, -.045)], 48), F), M['caliper_kit'], coll, smooth=30)


def cage(M, coll):
    r = .0195
    hoop = smooth_path([(2.075, -.600, .30), (2.070, -.592, .72), (2.060, -.560, .955), (2.050, -.490, 1.105), (2.045, -.370, 1.172), (2.045, 0, 1.190),
                        (2.045, .370, 1.172), (2.050, .490, 1.105), (2.060, .560, .955), (2.070, .592, .72), (2.075, .600, .30)], 12)
    parts = [tube(hoop, r, 22, up=(1, 0, 0))]
    parts.append(tube([(2.068, -.585, .800), (2.068, .585, .800)], r * .9, 20, up=(1, 0, 0)))
    parts.append(tube([(2.058, -.500, 1.080), (2.072, .575, .420)], r * .9, 20, up=(1, 0, 0)))
    for s in (1, -1):
        parts.append(tube(smooth_path([(2.055, s * .470, 1.120), (2.40, s * .468, 1.010), (2.86, s * .455, .720)], 12), r * .9, 20))
        parts.append(xform(rbox((.120, .110, .008), .003, 2), Matrix.Translation((2.86, s * .455, .700))))
        parts.append(tube([(2.40, s * .468, 1.010), (2.86, -s * .30, .712)], r * .8, 18))
        parts.append(xform(rbox((.006, .085, .012), .002, 2), Matrix.Translation((2.055, s * .478, 1.078)) @ Matrix.Rotation(s * -.75, 4, 'X')))
    obj('Roll cage', *merge(parts), M['cage'], coll)


def aux_gauges(M, coll):
    """Three gauges on top of the dash, angled at the driver."""
    for i, val in enumerate((.35, .62, .48)):
        c = np.array([1.010 - .012 * i, -.075 + .072 * i, .932 - .004 * i])
        F = np.array(frame(c, np.array([.93, -.34, .12])))
        obj('Aux gauge pod', *xform(lathe([(.0001, -.040), (.024, -.038), (.0315, -.020), (.0330, .008), (.0315, .011), (.0285, .010), (.0280, .002)], 48), F), M['satin_carbon'], coll, smooth=35)
        obj('Aux gauge face', *xform(lathe([(.0001, .0030), (.0282, .0030)], 48), F), M['dial'], coll)
        tk = []
        for k in range(13):
            a = math.radians(225 - 270 * k / 12)
            tk.append(xform(rbox((.0052 if k % 3 == 0 else .0032, .0006, .0011), .0002, 1), F @ np.array(Matrix.Rotation(a, 4, 'Y') @ Matrix.Translation((.0235, .0036, 0)))))
        obj('Aux gauge ticks', *merge(tk), M['dial_ink'], coll, smooth=None)
        a = math.radians(225 - 270 * val)
        obj('Aux gauge needle', *xform(rbox((.026, .0010, .0016), .0004, 1), F @ np.array(Matrix.Rotation(a, 4, 'Y') @ Matrix.Translation((.008, .0050, 0)))), M['needle'], coll)


def build(M, coll):
    seat(M, coll, DY, 'Driver bucket')
    seat(M, coll, -DY, 'Passenger bucket')
    race_wheel(M, coll)
    cage(M, coll)
    aux_gauges(M, coll)
