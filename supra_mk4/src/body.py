"""All exterior body panels, glass and lamp openings, cut from the one shell."""
import os
import numpy as np
import surface as S
from panels import (Piece, clip, spline, round_poly, sd_poly, sd_line, edge_return, mirror, flip)

GAP = .0042
H = GAP / 2 + .0014                     # half gap plus the edge roll


def shell(res):
    """Cached half shell."""
    src = os.path.join(os.path.dirname(__file__), 'surface.py')
    tag = f'{abs(hash(open(src).read())) if False else __import__("zlib").crc32(open(src, "rb").read()):x}_{res}'
    fn = os.path.join(os.environ.get('SUPRA_CACHE', '/tmp'), f'supra_shell_{tag}.npz')
    if os.path.exists(fn):
        z = np.load(fn)
        return Piece(z['v'], z['n'], z['f'])
    v, f, n = S.build_half(res)
    np.savez(fn, v=v, f=f, n=n)
    return Piece(v, n, f)


# ---------------------------------------------------- points on the surface
def _root(p0, d, t0, t1):
    ts = np.linspace(t0, t1, 400)
    P = p0 + ts[:, None] * d
    f = S.F(*P.T)
    i = np.where((f[:-1] > 0) & (f[1:] <= 0))[0][0]
    for _ in range(4):                            # refine the bracket 63-fold each pass
        ts = np.linspace(ts[i], ts[i + 1], 64)
        f = S.F(*(p0 + ts[:, None] * d).T)
        i = max(int(np.argmax(f <= 0)) - 1, 0)
    return p0 + ts[i + 1] * d


def on_front(y, z):
    return _root(np.array([-1.3, y, z]), np.array([1., 0, 0]), 0, 1.5)


def on_top(x, y):
    return _root(np.array([x, y, 1.6]), np.array([0, 0, -1.]), 0, 1.4)


def on_side(x, z):
    return _root(np.array([x, 1.3, z]), np.array([0, -1., 0]), 0, 1.2)


def on_rear(y, z):
    return _root(np.array([4.0, y, z]), np.array([-1., 0, 0]), 0, 1.5)


class Decal:
    """Oblique projection used for shapes that wrap round a corner."""

    def __init__(self, axis, pts3, reach=.6):
        self.a = np.array(axis, float) / np.linalg.norm(axis)
        up = np.array([0, 0, 1.0])
        self.u = np.cross(up, self.a)
        self.u /= np.linalg.norm(self.u)
        self.w = np.cross(self.a, self.u)
        self.c = np.mean(pts3, 0)
        self.poly = spline([tuple(self.to2(p)) for p in pts3], n=18)
        self.reach = reach

    def to2(self, p):
        q = np.asarray(p) - self.c
        return np.stack([q @ self.u, q @ self.w], -1)

    def sd(self, v):
        far = np.linalg.norm(v - self.c, axis=1) - self.reach
        back = -((v - self.c) @ self.a) - .30
        return np.maximum(sd_poly(self.to2(v), self.poly), np.maximum(far, back))


# ---------------------------------------------------------------- outlines
WS = round_poly([(.545, -.50), (.560, .30), (.700, .628), (1.335, .512), (1.262, .20), (1.250, -.50)],
                [.01, .5, .035, .05, .4, .01])
WS_FRIT = -.026

DLO = spline([(.795, .908, 'c'), (.92, .947), (1.05, .992), (1.20, 1.060), (1.35, 1.114), (1.50, 1.147),
              (1.65, 1.162), (1.80, 1.161), (1.95, 1.147), (2.10, 1.120), (2.25, 1.081), (2.40, 1.034),
              (2.55, .985), (2.665, .950), (2.700, .936), (2.665, .929), (2.40, .926), (2.0, .919), (1.5, .911),
              (1.1, .907)])
BPILLAR = [(1.985, .85), (2.005, 1.20)]          # slanted split between door and quarter glass

DOOR = spline([(.655, .955, 'c'), (.585, .84), (.556, .70), (.552, .52), (.572, .37), (.640, .292),
               (.80, .272), (1.30, .272), (1.78, .276), (1.920, .306), (1.985, .39), (2.004, .52),
               (1.998, .66), (1.982, .80), (1.985, .96, 'c')])

HOOD_FRONT = -.795
HOOD = round_poly([(HOOD_FRONT, -.40), (HOOD_FRONT + .012, .24), (HOOD_FRONT + .075, .385), (-.48, .530), (-.36, .640),
                   (-.14, .656), (.20, .680), (.520, .708), (.470, .36), (.440, -.40)],
                  [.01, .6, .09, .25, .10, .5, .8, .035, .8, .01])
COWL = round_poly([(.30, -.4), (.30, .60), (.52, .7065), (.690, .650), (.70, .30), (.62, -.4)],
                  [.01, .1, .03, .04, .3, .01])

HATCH = round_poly([(2.020, -.4), (2.030, .25), (2.075, .475), (2.35, .530), (2.80, .575), (3.20, .618),
                    (3.40, .640), (4.0, .650), (4.0, -.4)], [.01, .8, .09, .5, 1., 1., .3, .01, .01])
HATCH_LOW = .868
RGLASS = round_poly([(2.085, -.4), (2.095, .25), (2.130, .432), (2.50, .474), (3.02, .508), (3.150, .43),
                     (3.185, .20), (3.190, -.4)], [.01, .8, .06, .8, .11, .25, .8, .01])

BUMP_F = [(-1.2, .640), (-.90, .625), (-.74, .605), (-.55, .575), (-.40, .556), (-.20, .550)]
BUMP_R = [(2.6, .560), (2.85, .566), (3.05, .590), (3.25, .622), (3.40, .650), (3.8, .652)]

MOUTH = round_poly([(-.40, .392), (.330, .392), (.408, .372), (.372, .218), (-.40, .212)], [.01, .10, .045, .05, .01])
FOG = spline([(.462, .418), (.500, .449), (.600, .458), (.710, .455), (.790, .436), (.806, .405), (.770, .383),
              (.650, .374), (.520, .374), (.470, .388)])
DUCT = round_poly([(.462, .330), (.690, .332), (.735, .300), (.700, .236), (.448, .222)], [.03, .04, .03, .035, .035])
PLATE_R = round_poly([(-.30, .560), (.275, .560), (.262, .400), (-.30, .400)], [.01, .022, .022, .01])

SCOOP = spline([(2.014, .655), (2.060, .628), (2.098, .560), (2.100, .480), (2.070, .418), (2.014, .395),
                (1.990, .43, 'c'), (1.990, .62, 'c')])
FUEL = round_poly([(2.735, .845), (2.885, .845), (2.885, .715), (2.735, .715)], .038)
HANDLE = round_poly([(1.765, .812), (1.925, .815), (1.925, .770), (1.765, .767)], .018)
MARK_F = round_poly([(-.505, .520), (-.425, .528), (-.425, .496), (-.505, .488)], .012)
MARK_R = round_poly([(3.175, .556), (3.265, .572), (3.265, .538), (3.175, .522)], .012)

# ---- wide-body version
MOUTH_K = round_poly([(-.40, .462), (.350, .462), (.452, .418), (.418, .214), (-.40, .206)], [.01, .10, .05, .06, .01])
DUCT_K = round_poly([(.520, .452), (.690, .470), (.792, .430), (.752, .226), (.488, .214), (.500, .33)],
                    [.035, .06, .045, .045, .040, .30])
VENT_MID = round_poly([(-.455, -.4), (-.455, .10), (-.395, .215), (-.235, .240), (-.262, -.4)], [.01, .04, .03, .03, .01])
VENT_SIDE = round_poly([(-.135, .300), (-.105, .415), (.165, .462), (.150, .330)], [.022, .022, .022, .022])
FENDER_VENT = round_poly([(-.150, .700), (-.150, .795), (.170, .800), (.170, .712)], .020)
REAR_VENT = round_poly([(.610, .545), (.785, .530), (.775, .340), (.640, .335)], [.03, .03, .035, .035])
DIFF_CUT = round_poly([(-.40, .372), (.500, .372), (.610, .10), (-.40, .10)], [.01, .05, .01, .01])
ARCH_GROW = {'front': .018, 'rear': .030}        # wheel openings, clear of the wider tyres

HEAD_AXIS = (-.60, .36, .70)
TAIL = spline([(.352, .800), (.366, .840), (.44, .851), (.60, .850), (.735, .838), (.800, .802), (.815, .745),
               (.780, .695), (.68, .678), (.52, .681), (.41, .700), (.362, .745)])


def headlight():
    """Rounded bean: blunt inner end, convex upper edge, tip swept back on the fender."""
    pts = [on_front(.372, .632), on_front(.420, .598), on_front(.540, .588), on_front(.670, .592),
           on_side(-.600, .612), on_side(-.480, .660), on_side(-.392, .706), on_top(-.340, .772),
           on_top(-.345, .712), on_top(-.445, .592), on_top(-.560, .482), on_top(-.695, .400)]
    dc = Decal(HEAD_AXIS, pts)
    # final outline drawn in the projection plane (metres), tip at the left
    dc.poly = spline([(.279, -.043), (.258, -.107), (.141, -.142), (-.007, -.134), (-.100, -.080), (-.177, -.006),
                      (-.228, .058), (-.243, .108), (-.215, .146), (-.140, .149), (-.033, .121), (.093, .073),
                      (.224, -.004)], n=18)
    return dc


def split(pc, d, gap=H):
    return clip(pc, d + gap), clip(pc, gap - d)


def build(res=.009, log=print, kit=False):
    """Returns {name: (Piece, material, kind)}. Pieces touching the centre line
    are whole; side pieces are the +Y half, to be mirrored by the caller."""
    P, body = {}, shell(res)
    sd = lambda pc, *ax: pc.v[:, ax]
    out = {}

    def center(name, pc, mat, depth=.012, **k):
        full = mirror(pc)
        out[name] = (edge_return(full, depth, **k) if depth else full, mat, 'center')

    def sides(name, pc, mat, depth=.012, **k):
        out[name] = (edge_return(pc, depth, **k) if depth else pc, mat, 'side')

    # wheel arches
    for cx, cz, r in (S.ARCH_F, S.ARCH_R):
        d = np.hypot(body.v[:, 0] - cx, body.v[:, 2] - cz) - r - (ARCH_GROW['front' if cx < 1 else 'rear'] if kit else 0)
        low = np.where(body.v[:, 1] > .25, d, 1.0)
        body = clip(body, -low)

    # dark inner shell that stops light leaking through the shut lines
    inn = body
    for sel, ax, poly in ((inn.v[:, 2] > .85, (0, 1), WS), (None, (0, 2), DLO), (None, (0, 1), RGLASS)):
        d = sd_poly(sd(inn, *ax), poly)
        if poly is WS:
            d = np.where(inn.v[:, 2] > .85, d, 1.0)
        elif poly is DLO:
            d = np.where(inn.v[:, 1] > .3, d, 1.0)
        else:
            d = np.where((inn.v[:, 0] > 1.8) & (inn.v[:, 0] < 3.4), d, 1.0)
        inn = clip(inn, -d + .010 * 0 - .004)
    inn = clip(inn, -(headlight().sd(inn.v) - .004))
    holes = [(TAIL, 1), (PLATE_R, 1)]
    holes += [(MOUTH_K, 0), (DUCT_K, 0), (REAR_VENT, 1), (DIFF_CUT, 1)] if kit else [(MOUTH, 0), (FOG, 0), (DUCT, 0)]
    if kit:                                       # the engine bay is open under the hood
        d = np.where((inn.v[:, 2] > .55) & (inn.v[:, 0] < .9), sd_poly(sd(inn, 0, 1), HOOD), 1.0)
        inn = clip(inn, -(d + .030))
        d = np.where((inn.v[:, 2] > .60) & (np.abs(inn.v[:, 0]) < .4), sd_poly(sd(inn, 0, 1), FENDER_VENT), 1.0)
        inn = clip(inn, -(d - .004))
    for poly, rear in holes:
        x = inn.v[:, 0]
        d = np.where(x > 3.1 if rear else x < -.3, sd_poly(sd(inn, 1, 2), poly), 1.0)
        inn = clip(inn, -(d - .004))
    d = np.where(inn.v[:, 1] > .3, sd_poly(sd(inn, 0, 2), SCOOP), 1.0)
    inn = clip(inn, -(d - .004))
    inn = Piece(inn.v - inn.n * .0165, inn.n, inn.f)
    inn.v[np.abs(inn.n[:, 1]) < 1e-9, 1] = 0
    out['inner_shell'] = (mirror(inn), 'void', 'center')

    # windscreen: black ceramic border, then clear glass
    d = np.where(body.v[:, 2] > .85, sd_poly(sd(body, 0, 1), WS), 1.0)
    ws, body = split(body, d, .0045)
    d = sd_poly(sd(ws, 0, 1), WS) - WS_FRIT
    center('windshield_glass', clip(ws, d), 'glass', 0)
    center('windshield_frit', clip(ws, -d), 'frit', .006)

    # side glass
    m = lambda pc: (pc.v[:, 1] > .3)
    d = np.where(m(body), sd_poly(sd(body, 0, 2), DLO), 1.0)
    dlo, body = split(body, d, .003)
    inner = sd_poly(sd(dlo, 0, 2), DLO) + .0125
    glass, seal = clip(dlo, inner), clip(dlo, -inner)
    sides('window_seal', seal, 'rubber', .008)
    b0, b1 = np.array(BPILLAR[0]), np.array(BPILLAR[1])
    t = (b1 - b0) / np.linalg.norm(b1 - b0)
    pil = lambda pc: (pc.v[:, 0] - b0[0]) * t[1] - (pc.v[:, 2] - b0[1]) * t[0]
    sides('door_glass', clip(glass, pil(glass) + .016), 'glass_tint', 0)
    q = clip(glass, -pil(glass) + .016)
    sides('quarter_glass', q, 'glass_tint', 0)
    b = clip(glass, np.abs(pil(glass)) - .0145)
    sides('b_pillar', b, 'black_gloss', .006)

    # headlights
    hl = headlight()
    lens, body = split(body, hl.sd(body.v), .003)
    out['_headlight'] = (lens, hl, 'raw')
    sides('headlight_lens', lens, 'lens', .010)

    # hood and cowl
    front = lambda pc: pc.v[:, 2] > .55
    d = np.where(front(body) & (body.v[:, 0] < .9), sd_poly(sd(body, 0, 1), HOOD), 1.0)
    hood, body = split(body, d)
    if kit:
        under = Piece(hood.v - hood.n * .017, -hood.n, np.array([[*[int(i) for i in r if i >= 0][::-1], *[-1] * int((r < 0).sum())] for r in hood.f]))
        for nm, poly in (('hood_vent_mid', VENT_MID), ('hood_vent_side', VENT_SIDE)):
            hole, hood = split(hood, sd_poly(sd(hood, 0, 1), poly), .001)
            out['_' + nm] = (hole, None, 'raw')
            under = clip(under, -(sd_poly(sd(under, 0, 1), poly) - .004))
        under = clip(under, sd_poly(sd(under, 0, 1), HOOD) + .022)
        out['hood_inner'] = (mirror(under), 'satin_carbon', 'center')
    center('hood', hood, 'carbon' if kit else 'paint', .016)
    d = np.where((body.v[:, 2] > .80) & (body.v[:, 0] < .75), sd_poly(sd(body, 0, 1), COWL), 1.0)
    cowl, body = split(body, d, .002)
    center('cowl', cowl, 'black_plastic', .010)

    # hatch and rear glass
    d = np.where(body.v[:, 0] > 1.8, sd_poly(sd(body, 0, 1), HATCH), 1.0)
    d = np.where(body.v[:, 0] > 3.2, np.maximum(d, HATCH_LOW - body.v[:, 2]), d)
    hatch, body = split(body, d)
    d = np.where(hatch.v[:, 0] < 3.4, sd_poly(sd(hatch, 0, 1), RGLASS), 1.0)
    rg, hatch = split(hatch, d, .002)
    center('hatch', hatch, 'paint', .014)
    d = sd_poly(sd(rg, 0, 1), RGLASS) + .034
    center('rear_glass', clip(rg, d), 'glass_tint', 0)
    center('rear_glass_frit', clip(rg, -d), 'frit', .005)

    # tail lamps
    d = np.where(body.v[:, 0] > 3.1, sd_poly(sd(body, 1, 2), TAIL), 1.0)
    tl, body = split(body, d, .003)
    out['_taillight'] = (tl, None, 'raw')
    sides('taillight_lens', tl, 'lens', .010)

    # doors, with the recess for the handle
    d = np.where(m(body), sd_poly(sd(body, 0, 2), DOOR), 1.0)
    d = np.where((body.v[:, 2] > .86) & (body.v[:, 0] < .80), np.maximum(d, body.v[:, 2] - .905), d)
    d = np.where(body.v[:, 2] > .95, 1.0, d)
    door, body = split(body, d)
    d = sd_poly(sd(door, 0, 2), HANDLE)
    handle, door = split(door, d, .0032)
    sides('door', door, 'paint', .013)
    sides('door_handle', handle, 'paint', .010)

    # bumpers
    fb = sd_line(sd(body, 0, 2), BUMP_F)
    d = np.where(body.v[:, 0] < -.20, fb, 1.0)
    nose_top = np.maximum(body.v[:, 0] + .72, np.abs(body.v[:, 1]) - .52)
    d = np.where(body.v[:, 0] < -.5, np.minimum(d, nose_top), d)
    bf, body = split(body, d)
    for name, poly in ((('mouth', MOUTH_K), ('duct', DUCT_K)) if kit else (('mouth', MOUTH), ('duct', DUCT), ('foglight', FOG))):
        d = np.where(bf.v[:, 0] < -.3, sd_poly(sd(bf, 1, 2), poly), 1.0)
        hole, bf = split(bf, d, .001)
        out['_' + name] = (hole, None, 'raw')
    if not kit:
        sides('foglight_lens', out['_foglight'][0], 'lens', .006)
    d = sd_poly(sd(bf, 0, 2), MARK_F)
    mk, bf = split(bf, d, .0015)
    sides('marker_front', mk, 'amber', .004)
    center('front_bumper', bf, 'paint', .018)

    d = np.where(body.v[:, 0] > 2.6, sd_line(sd(body, 0, 2), BUMP_R), 1.0)
    br, body = split(body, d)
    d = np.where(br.v[:, 0] > 3.3, sd_poly(sd(br, 1, 2), PLATE_R), 1.0)
    pl, br = split(br, d, .001)
    out['_plate'] = (pl, None, 'raw')
    d = np.where(br.v[:, 1] > .4, sd_poly(sd(br, 0, 2), MARK_R), 1.0)
    mk, br = split(br, d, .0015)
    sides('marker_rear', mk, 'red_lens', .004)
    if kit:
        d = np.where(br.v[:, 0] > 3.2, sd_poly(sd(br, 1, 2), REAR_VENT), 1.0)
        hole, br = split(br, d, .001)
        out['_rear_vent'] = (hole, None, 'raw')
        br = clip(br, -np.where(br.v[:, 0] > 3.2, sd_poly(sd(br, 1, 2), DIFF_CUT), 1.0))
    full = mirror(br)
    e = np.full(len(full.v), 1.0) if kit else np.hypot((full.v[:, 1] - .520) / 1.22, full.v[:, 2] - .258) - .070
    full = clip(full, -np.where(full.v[:, 0] > 3.2, e, 1.0), project=False)
    out['rear_bumper'] = (edge_return(full, .018), 'paint', 'center')

    # side intake
    d = np.where(m(body), sd_poly(sd(body, 0, 2), SCOOP), 1.0)
    sc, body = split(body, d, .001)
    out['_scoop'] = (sc, None, 'raw')

    # front fender separated from the pillar and the sill
    d = np.where(body.v[:, 0] < 1.0, body.v[:, 0] - .600, 1.0)
    fender, body = split(body, d)
    if kit:
        d = np.where((fender.v[:, 2] > .60) & (np.abs(fender.v[:, 0]) < .4), sd_poly(sd(fender, 0, 1), FENDER_VENT), 1.0)
        hole, fender = split(fender, d, .001)
        out['_fender_vent'] = (hole, None, 'raw')
    sides('front_fender', fender, 'paint', .013)

    # rear panel between the lamps goes with the body; fuel door on the left only
    out['_body_side'] = (body, None, 'raw')
    center('body_shell', body, 'paint', .013)
    log('panels:', {k: len(v[0].f) for k, v in out.items()})
    return out
