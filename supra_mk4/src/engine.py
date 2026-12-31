"""Turbocharged straight-six and everything around it under the hood."""
import math
import numpy as np
from mathutils import Matrix
import surface as S
import body as B
from geo import (obj, lathe, merge, xform, frame, rbox, tube, sweep, circle, smooth_path, sdf_mesh, sd_box, sd_capsule, resample)
from panels import round_poly, spline
from surface import smin, smax

X0, X1 = -.235, .400                              # front and back of the block
CYL = np.linspace(-.165, .330, 6)                 # bore centres
T = Matrix.Translation


def bolt(p, axis, r=.0055, h=.005):
    up = (1, 0, 0) if abs(axis[0]) < .9 else (0, 1, 0)
    return xform(lathe([(.0001, h), (r * .55, h), (r * .60, h * .55), (r * .95, h), (r, h * .8), (r, 0)], 6), frame(p, axis, up=up))


def clamp(p, axis, r):
    up = (0, 0, 1) if abs(axis[2]) < .9 * np.linalg.norm(axis) else (1, 0, 0)
    F = np.array(frame(p, axis, up=up))
    band = xform(lathe([(r, -.0055), (r + .0016, -.0055), (r + .0016, .0055), (r, .0055)], 40, closed=True), F)
    screw = xform(rbox((.016, .010, .009), .002, 2), F @ np.array(T((0, 0, r + .005))))
    return merge([band, screw])


def hose(name, pts, r, mat, coll, M, clamps=True):
    p = smooth_path(pts, 14)
    obj(name, *tube(p, r, 24), mat, coll)
    if clamps:
        obj(name + ' clamps', *merge([clamp(p[3], p[4] - p[2], r), clamp(p[-4], p[-3] - p[-5], r)]), M['steel'], coll, smooth=30)


def block(M, C):
    def blk(p):
        d = sd_box(p, ((X0 + X1) / 2, 0, .455), ((X1 - X0) / 2, .110, .165), .018)
        a = np.abs(p[..., 1])
        # cylinder barrels show through the casting, webs between them
        w = np.min(np.stack([np.abs(p[..., 0] - c) for c in CYL]), 0)
        d = d - .010 * np.exp(-(w / .030) ** 2) * (a > .07) * np.exp(-((p[..., 2] - .50) / .075) ** 2)
        d = smin(d, sd_box(p, ((X0 + X1) / 2, 0, .335), ((X1 - X0) / 2 + .004, .128, .022), .008), .02)
        return smin(d, sd_box(p, (.09, 0, .255), (.27, .100, .070), .03), .02)
    v, f, n = sdf_mesh(blk, (X0 - .03, -.16, .17), (X1 + .03, .16, .64), .0065)
    obj('Engine block', v, f, M['iron'], C, normals=n)
    obj('Cylinder head', *xform(rbox((X1 - X0 + .004, .236, .085), .010, 3), T(((X0 + X1) / 2, 0, .660))), M['cast'], C)
    obj('Head gasket', *xform(rbox((X1 - X0 + .008, .240, .004), .001, 1), T(((X0 + X1) / 2, 0, .6175))), M['steel'], C)
    # twin cam covers with raised ribs, coil pack valley between
    for s in (1, -1):
        def cov(p):
            q = p - np.array([(X0 + X1) / 2, s * .066, .714])
            d = sd_box(q, (0, 0, 0), ((X1 - X0) / 2 - .003, .043, .032), .022)
            rib = np.abs(((p[..., 0] / .0215) % 1) - .5) * .0215
            return d - .0022 * np.exp(-(rib / .0032) ** 2) * (np.abs(q[..., 1]) < .026) * (np.abs(q[..., 0]) < .285) * (q[..., 2] > 0)
        v, f, n = sdf_mesh(cov, (X0 - .01, s * .066 - .055, .67), (X1 + .01, s * .066 + .055, .76), .0036)
        obj('Cam cover', v, f, M['crackle'], C, normals=n)
        obj('Cam cover bolts', *merge([bolt((x, s * .066 + o, .7245 if abs(o) < .03 else .705), (0, 0, 1)) for x in np.linspace(X0 + .03, X1 - .03, 7) for o in (.0345, -.0345)]), M['chrome'], C, smooth=25)
    obj('Coil valley', *xform(rbox((X1 - X0 - .03, .050, .020), .004, 2), T(((X0 + X1) / 2, 0, .712))), M['black_satin'], C)
    coils, wires = [], []
    for x in CYL:
        coils += [xform(rbox((.044, .036, .024), .006, 3), T((x, 0, .735))), xform(rbox((.018, .014, .012), .003, 2), T((x + .024, 0, .738)))]
        wires.append(tube(smooth_path([(x + .030, 0, .738), (x + .040, .014, .744), (x + .030, .026, .742)], 6), .0032, 8))
    obj('Coil packs', *merge(coils), M['black_plastic'], C)
    obj('Coil wiring', *merge(wires + [tube([(X0 + .02, .026, .742), (X1 + .02, .026, .742)], .0055, 10)]), M['rubber'], C)
    obj('Oil cap', *xform(lathe([(.0001, .020), (.014, .020), (.0175, .017), (.019, .004), (.024, .002), (.0245, 0)], 40), T((-.168, .066, .744)) @ Matrix.Rotation(math.pi / 2, 4, 'X')), M['titanium'], C, smooth=30)
    # front: cam gears, crank pulley, accessories and the belt round them
    ax = (-1, 0, 0)
    for s in (1, -1):
        g = [(.0001, .010), (.012, .010), (.013, .006), (.044, .006), (.046, .011), (.0505, .011), (.0505, -.011), (.0001, -.011)]
        obj('Cam gear', *xform(lathe(g, 72), frame((X0 - .018, s * .066, .690), ax)), M['caliper_kit'], C, smooth=25)
        obj('Cam gear bolts', *merge([bolt((X0 - .025, s * .066 + .028 * math.cos(a), .690 + .028 * math.sin(a)), ax, .0050) for a in np.linspace(0, 2 * np.pi, 5, endpoint=False)]), M['chrome'], C, smooth=25)
    obj('Timing cover', *xform(rbox((.020, .220, .270), .012, 3), T((X0 - .010, 0, .485))), M['black_satin'], C)
    pul = [((0, .330), .068), ((.150, .470), .034), ((-.155, .430), .046), ((0, .520), .040), ((.085, .575), .024)]
    for i, ((y, z), r) in enumerate(pul):
        rim = [(.0001, .004), (r * .35, .006), (r * .45, -.002), (r * .80, -.002), (r * .88, .010)]
        for k in range(5):
            rim += [(r, .010 - k * .005), (r * .955, .0075 - k * .005)]
        rim += [(r, -.015), (.0001, -.015)]
        obj('Pulley', *xform(lathe(rim, 72), frame((X0 - .048, y, z), ax)), M['black_satin' if i else 'titanium'], C, smooth=25)
    # belt: convex hull of the pulley circles
    P = np.vstack([[(y + r * 1.02 * math.cos(a), z + r * 1.02 * math.sin(a)) for a in np.linspace(0, 2 * np.pi, 60, endpoint=False)] for (y, z), r in pul])
    P = P[np.lexsort((P[:, 1], P[:, 0]))]
    cr = lambda o, a, b: (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    hull = []
    for seq in (P, P[::-1]):
        h = []
        for q in seq:
            while len(h) > 1 and cr(h[-2], h[-1], q) <= 0:
                h.pop()
            h.append(q)
        hull += h[:-1]
    h = np.array(hull)
    v = np.vstack([np.column_stack([np.full(len(h), X0 - .048 + dx), h * k]) for dx, k in ((-.011, 1), (.011, 1), (.011, 1.012), (-.011, 1.012))])
    m = len(h)
    obj('Drive belt', v, [(a * m + i, a * m + (i + 1) % m, ((a + 1) % 4) * m + (i + 1) % m, ((a + 1) % 4) * m + i) for a in range(4) for i in range(m)], M['belt_rubber'], C, smooth=30)
    obj('Alternator', *xform(lathe([(.0001, -.115), (.050, -.115), (.060, -.100), (.062, -.030), (.056, -.018), (.0001, -.018)], 48), frame((X0 - .048, -.155, .430), ax)), M['cast'], C, smooth=30)
    obj('Alternator fins', *merge([xform(rbox((.060, .003, .018), .001, 1), T((X0 + .018, -.155 + .060 * math.cos(a), .430 + .060 * math.sin(a))) @ Matrix.Rotation(a - math.pi / 2, 4, 'X')) for a in np.linspace(0, 2 * np.pi, 22, endpoint=False)]), M['alu'], C, smooth=30)


def intake(M, C):
    """Left side: plenum, six runners, throttle body, fuel rail and charge pipe."""
    ps = np.array([-.190, -.270, .690]), np.array([.375, -.262, .676])
    obj('Intake plenum', *sweep(np.linspace(*ps, 24), circle(1, 40), scale=np.stack([np.linspace(.056, .040, 24), np.linspace(.048, .036, 24)], 1)), M['cast'], C)
    for p, r, d in ((ps[0], .058, -1), (ps[1], .042, 1)):
        obj('Plenum cap', *xform(lathe([(.0001, .014), (r * .6, .012), (r * .95, .004), (r * 1.06, .002), (r * 1.06, -.008), (r, -.009)], 44), frame(p, (d, 0, 0))), M['cast'], C, smooth=30)
    run, fl, inj = [], [], []
    for x in CYL:
        run.append(tube(smooth_path([(x, -.262, .650), (x, -.248, .612), (x, -.205, .618), (x, -.160, .650), (x, -.116, .664)], 10), .0205, 22, up=(1, 0, 0)))
        fl.append(xform(rbox((.066, .010, .054), .004, 2), T((x, -.122, .664))))
        fl += [bolt((x + o, -.128, .664 + w), (0, -1, 0)) for o, w in ((.027, .018), (-.027, -.018))]
        inj += [xform(lathe([(.0001, .046), (.0060, .046), (.0068, .030), (.0085, .028), (.0085, .010), (.0055, .008), (.0055, 0)], 18), frame((x, -.140, .694), (0, -.45, .9), up=(1, 0, 0)))]
    obj('Intake runners', *merge(run), M['cast'], C)
    obj('Runner flanges', *merge(fl), M['cast'], C, smooth=30)
    obj('Injectors', *merge(inj), M['harness'], C, smooth=30)
    obj('Fuel rail', *xform(rbox((.560, .020, .020), .004, 2), T((.083, -.163, .742))), M['titanium'], C)
    thr = frame((-.222, -.270, .690), (-1, 0, 0))
    obj('Throttle body', *xform(lathe([(.034, -.02), (.044, -.018), (.044, .010), (.038, .014), (.038, .046), (.042, .048), (.042, .058), (.033, .058)], 48), thr), M['titanium'], C, smooth=30)
    hose('Throttle hose', [(-.275, -.270, .690), (-.330, -.272, .688), (-.385, -.290, .665)], .040, M['silicone'], C, M)
    pipe = smooth_path([(-.375, -.287, .670), (-.440, -.325, .620), (-.520, -.372, .520), (-.625, -.400, .430), (-.700, -.400, .400)], 14)
    obj('Charge pipe', *tube(pipe, .0365, 30), M['chrome'], C)
    # blow-off valve on the charge pipe
    q = pipe[15]
    bov = frame(q + [0, .030, .022], (0, .5, .86), up=(1, 0, 0))
    obj('Blow-off valve', *xform(lathe([(.0001, .072), (.010, .072), (.022, .066), (.024, .040), (.027, .038), (.027, .032), (.019, .030), (.017, 0)], 44), bov), M['caliper_kit'], C, smooth=30)


def exhaust_side(M, C):
    """Right side: tubular header, one big turbo, filter and heat shielding."""
    col = np.array([.075, .262, .575])
    prim, fl = [], []
    for i, x in enumerate(CYL):
        off = (i - 2.5) * .010
        prim.append(tube(smooth_path([(x, .118, .650), (x, .165, .640), (x * .72 + .02, .215 + abs(off) * .5, .600 - .012 * (i % 2)), (col[0] + off * 1.5, .250, .560), (col[0] + off * .8, .268, .575 + .012)], 12), .0165, 20, up=(1, 0, 0)))
        fl += [xform(rbox((.060, .010, .050), .004, 2), T((x, .123, .652))), bolt((x + .023, .128, .670), (0, 1, 0)), bolt((x - .023, .128, .634), (0, 1, 0))]
    obj('Header primaries', *merge(prim), M['ceramic'], C)
    obj('Header flanges', *merge(fl), M['steel'], C, smooth=30)
    tc = np.array([-.010, .330, .640])            # turbo centre, shaft along X

    def volute(cx, r0, r1, w, out):
        """Snail housing: a tube whose section grows round the wheel, then a straight outlet."""
        a = np.linspace(-.3, 2 * np.pi - .35, 60)
        rs = np.linspace(w * .42, w, 60)
        R = r0 + rs * .75
        p = np.column_stack([np.full(60, cx), tc[1] + R * np.cos(a) * out, tc[2] + R * np.sin(a)])
        t = p[-1] - p[-2]
        t /= np.linalg.norm(t)
        p = np.vstack([p, p[-1] + t * .035, p[-1] + t * .075])
        rs = np.r_[rs, w, w * 1.02]
        return p, rs
    p, rs = volute(tc[0] - .070, .050, .1, .033, -1)
    obj('Compressor housing', *sweep(p, circle(1, 28), up=(1, 0, 0), scale=rs), M['chrome'], C)
    obj('Compressor face', *xform(lathe([(.036, .064), (.044, .066), (.047, .060), (.046, .030), (.060, .020), (.072, -.004), (.060, -.030), (.0001, -.032)], 60), frame(tc - [.070, 0, 0], (-1, 0, 0))), M['chrome'], C, smooth=35)
    q, qs = volute(tc[0] + .062, .046, .1, .035, 1)
    obj('Turbine housing', *sweep(q, circle(1, 24), up=(1, 0, 0), scale=qs), M['turbine'], C)
    obj('Turbine outlet', *xform(lathe([(.0001, -.03), (.066, -.026), (.068, .012), (.050, .030), (.048, .052), (.058, .054), (.058, .066), (.040, .066)], 48), frame(tc + [.062, 0, 0], (1, 0, 0))), M['turbine'], C, smooth=30)
    obj('Turbo bearing housing', *xform(lathe([(.030, -.045), (.040, -.035), (.030, -.020), (.030, .018), (.044, .030), (.050, .040)], 40), frame(tc, (1, 0, 0))), M['cast'], C)
    blades = []
    for a in np.linspace(0, 2 * np.pi, 11, endpoint=False):
        blades.append(xform(rbox((.0012, .030, .019), .0004, 1), T(tc - [.108, 0, 0]) @ Matrix.Rotation(a, 4, 'X') @ T((0, 0, .0175)) @ Matrix.Rotation(.7, 4, 'Z')))
    obj('Compressor wheel', *merge(blades + [xform(lathe([(.0001, .020), (.005, .014), (.0085, 0), (.010, -.014)], 24), frame(tc - [.108, 0, 0], (-1, 0, 0)))]), M['alu'], C, smooth=30)
    # intake pipe and pleated cone filter toward the headlight
    hose('Turbo inlet hose', [tuple(tc - [.130, 0, 0]), tuple(tc - [.180, -.012, 0]), tuple(tc + [-.240, .040, -.006])], .046, M['silicone'], C, M)
    a = np.linspace(0, 2 * np.pi, 121)[:-1]
    fp = np.array(tc + [-.245, .042, -.007])
    d = np.array([-1, .22, -.10]) / np.linalg.norm([-1, .22, -.10])
    F = np.array(frame(fp, d))
    rows = []
    for h, r in ((.010, .064), (.120, .050)):
        rr = r + .0045 * np.sign(np.sin(a * 30)) * np.abs(np.sin(a * 30)) ** .5
        rows.append(np.column_stack([rr * np.cos(a), np.full(120, h), rr * np.sin(a)]))
    v = np.vstack(rows)
    obj('Air filter', *xform((v, [(i, (i + 1) % 120, 120 + (i + 1) % 120, 120 + i) for i in range(120)]), F), M['harness'], C, smooth=20)
    obj('Air filter ends', *merge([xform(lathe([(.046, -.004), (.070, -.002), (.072, .012), (.066, .014)], 48), F), xform(lathe([(.056, .116), (.057, .126), (.040, .132), (.0001, .118)], 48), F)]), M['rubber'], C, smooth=30)
    # compressor outlet to the intercooler, downpipe, wastegate
    e = p[-1]
    pt = smooth_path([tuple(e), (e[0] - .02, e[1] + .012, e[2] - .070), (-.260, .395, .440), (-.460, .410, .400), (-.620, .402, .380), (-.700, .400, .375)], 14)
    obj('Hot side pipe', *tube(pt, .031, 28), M['chrome'], C)
    dp = smooth_path([tuple(tc + [.125, 0, 0]), tuple(tc + [.185, 0, -.030]), (.235, .330, .470), (.270, .250, .300), (.300, .10, .220)], 12)
    obj('Downpipe', *tube(dp, .038, 26), M['turbine'], C)
    wg = frame((.150, .285, .560), (.2, .8, .55), up=(1, 0, 0))
    obj('Wastegate', *xform(lathe([(.0001, .088), (.012, .088), (.031, .078), (.033, .052), (.036, .050), (.036, .042), (.022, .040), (.020, 0)], 44), wg), M['caliper_kit'], C, smooth=30)
    # louvred heat shield above the header
    v, f = [], []
    xs, ts = np.linspace(-.05, .345, 40), np.linspace(0, 1, 14)
    for x in xs:
        for u in ts:
            an = .15 + 1.15 * u
            v.append((x, .128 + .100 * math.sin(an), .612 + .088 * math.cos(an) + .0030 * math.sin(x * 2 * math.pi / .040)))
    f = [(i * 14 + j, i * 14 + j + 1, (i + 1) * 14 + j + 1, (i + 1) * 14 + j) for i in range(39) for j in range(13)]
    obj('Heat shield', v, [g[::-1] for g in f], M['titanium'], C, smooth=60)


def bay(M, C):
    # radiator, shroud, fans, top tank and hoses
    xr = -.560
    obj('Kit radiator', *xform(rbox((.036, .640, .340), .006, 2), T((xr, 0, .465))), M['alu'], C)
    obj('Radiator top tank', *xform(rbox((.052, .650, .042), .016, 4), T((xr, 0, .640))), M['black_satin'], C)
    obj('Radiator cap', *xform(lathe([(.0001, .014), (.012, .014), (.017, .011), (.019, .003), (.021, 0)], 32), T((xr, .220, .668)) @ Matrix.Rotation(math.pi / 2, 4, 'X')), M['titanium'], C, smooth=30)
    obj('Fan shroud', *xform(rbox((.022, .630, .330), .006, 2), T((xr + .032, 0, .465))), M['black_plastic'], C)
    for y in (-.155, .155):
        obj('Fan ring', *xform(lathe([(.138, -.010), (.142, .012), (.148, .012), (.150, -.010)], 72), frame((xr + .046, y, .465), (1, 0, 0))), M['black_satin'], C, smooth=30)
        bl = [xform(rbox((.004, .042, .098), .0018, 2), T((xr + .050, y, .465)) @ Matrix.Rotation(a, 4, 'X') @ T((0, 0, .082)) @ Matrix.Rotation(.5, 4, 'Z')) for a in np.linspace(0, 2 * np.pi, 9, endpoint=False)]
        bl.append(xform(lathe([(.0001, .014), (.030, .013), (.036, .008), (.036, -.008)], 40), frame((xr + .050, y, .465), (1, 0, 0))))
        obj('Fan', *merge(bl), M['black_plastic'], C, smooth=30)
    hose('Top radiator hose', [(xr + .030, .150, .632), (-.470, .140, .640), (-.390, .070, .622), (X0 - .010, .030, .612)], .019, M['silicone'], C, M)
    hose('Lower radiator hose', [(xr + .030, -.240, .335), (-.460, -.220, .330), (-.360, -.140, .350), (X0 - .010, -.070, .380)], .019, M['silicone'], C, M)
    # painted inner fenders, slam panel and firewall
    xs = np.linspace(-.285, .455, 44)
    for s in (1, -1):
        rows = []
        for x in xs:
            top = B.on_top(x, .555)[2] - .030
            rows.append([(x, s * .585, .24), (x, s * .575, .55), (x, s * .560, top - .040), (x, s * .568, top - .010), (x, s * .600, top - .006)])
        v = np.array(rows).reshape(-1, 3)
        f = [(i * 5 + j, i * 5 + j + 1, (i + 1) * 5 + j + 1, (i + 1) * 5 + j) for i in range(43) for j in range(4)]
        obj('Inner fender', v, f if s < 0 else [g[::-1] for g in f], M['bay'], C, smooth=40)
        # strut tower, top mount and adjuster
        c = np.array([.030, s * .520, 0])
        zt = B.on_top(.03, .52)[2] - .068
        obj('Strut tower', *xform(lathe([(.0001, zt - .012), (.066, zt - .012), (.084, zt - .020), (.104, zt - .080), (.108, .42)], 56), T(c) @ Matrix.Rotation(math.pi / 2, 4, 'X')), M['bay'], C, smooth=40)
        obj('Strut top mount', *xform(lathe([(.0001, .020), (.010, .020), (.012, .010), (.030, .008), (.052, .006), (.055, 0), (.055, -.01)], 48), T(c + [0, 0, zt - .010]) @ Matrix.Rotation(math.pi / 2, 4, 'X')), M['caliper_kit'], C, smooth=30)
        obj('Strut top bolts', *merge([bolt(c + [.040 * math.cos(a), .040 * math.sin(a), zt - .004], (0, 0, 1), .0070, .008) for a in np.linspace(.5, 2 * np.pi + .5, 3, endpoint=False)]), M['chrome'], C, smooth=25)
        obj('Strut brace mount', *xform(rbox((.110, .090, .006), .003, 2), T(c + [.030, -s * .010, zt + .002])), M['titanium'], C)
    zb = B.on_top(.03, .52)[2] - .050
    obj('Strut brace', *tube(smooth_path([(.085, -.500, zb), (.090, -.420, .788), (.092, 0, .792), (.090, .420, .788), (.085, .500, zb)], 14), .0145, 24, up=(1, 0, 0)), M['carbon'], C)
    fw = [(.452, .20), (.452, .70), (.440, .80), (.425, .868)]
    ys = np.linspace(-.60, .60, 30)
    v = [(x - .03 * abs(y) ** 2, y, min(z, B.on_top(x - .03 * abs(y) ** 2, abs(y))[2] - .034)) for x, z in fw for y in ys]
    obj('Firewall', v, [(i * 30 + j, i * 30 + j + 1, (i + 1) * 30 + j + 1, (i + 1) * 30 + j) for i in range(3) for j in range(29)], M['bay'], C, smooth=40)
    # slam panel follows the front edge of the hood between the lamps
    hf = B.HOOD_FRONT
    ys = np.linspace(-.375, .375, 60)
    rows = []
    for y in ys:                                  # carbon cooling plate from the nose back to the radiator
        x0 = float(np.interp(abs(y), [0, .24, .33, .375], [hf, hf + .012, hf + .036, hf + .066]))
        z = B.on_top(x0 + .030, abs(y))[2] - .024
        rows.append([(x0 + .012, y, z - .070), (x0 + .013, y, z - .004), (x0 + .018, y, z), (x0 + .074, y, z + .006), (x0 + .082, y, z + .004), (-.590, y, .672), (-.545, y, .666), (-.540, y, .655)])
    v = np.array(rows).reshape(-1, 3)
    obj('Slam panel', v, [(i * 8 + j, (i + 1) * 8 + j, (i + 1) * 8 + j + 1, i * 8 + j + 1) for i in range(59) for j in range(7)], M['carbon'], C, smooth=40)
    zl = B.on_top(hf + .045, 0)[2] - .032
    obj('Hood latch', *merge([xform(rbox((.040, .070, .012), .004, 3), T((hf + .045, 0, zl))), tube(smooth_path([(hf + .045, -.018, zl), (hf + .045, -.016, zl + .014), (hf + .045, .016, zl + .014), (hf + .045, .018, zl)], 6), .0030, 10, up=(1, 0, 0))]), M['steel'], C)
    obj('Slam panel bolts', *merge([bolt((hf + .052, y, B.on_top(hf + .045, abs(y))[2] - .029), (0, 0, 1), .0062, .005) for y in (-.27, -.18, -.09, .09, .18, .27)]), M['chrome'], C, smooth=25)
    # brake booster, master cylinder, bottles, battery, fuse box
    obj('Brake booster', *xform(lathe([(.0001, .070), (.045, .068), (.090, .046), (.104, .034), (.108, .024), (.104, .014), (.095, 0), (.0001, -.01)], 56), frame((.425, -.395, .700), (-1, 0, 0))), M['black_satin'], C, smooth=30)
    obj('Master cylinder', *merge([tube([(.360, -.395, .700), (.235, -.395, .700)], .021, 24), xform(rbox((.020, .070, .050), .006, 3), T((.348, -.395, .700)))]), M['cast'], C)
    obj('Brake fluid bottle', *xform(rbox((.105, .052, .048), .012, 4), T((.292, -.395, .748))), M['bottle'], C)
    obj('Brake fluid cap', *xform(lathe([(.0001, .014), (.020, .014), (.023, .011), (.023, 0)], 32), T((.292, -.395, .770)) @ Matrix.Rotation(math.pi / 2, 4, 'X')), M['black_satin'], C, smooth=30)
    for y in (-.36, -.43):
        obj('Brake line', *tube(smooth_path([(.27, -.395, .70), (.25, y, .665), (.30, y - .03, .60), (.43, y - .04, .56)], 10), .0028, 8), M['steel'], C)
    obj('Battery', *xform(rbox((.185, .130, .150), .008, 3), T((-.215, -.455, .585))), M['black_plastic'], C)
    obj('Battery lid', *xform(rbox((.188, .133, .022), .006, 3), T((-.215, -.455, .660))), M['harness'], C)
    obj('Battery posts', *merge([xform(lathe([(.0001, .016), (.0075, .016), (.0085, 0)], 20), T((x, -.440, .670)) @ Matrix.Rotation(math.pi / 2, 4, 'X')) for x in (-.275, -.155)]), M['steel'], C)
    obj('Battery cables', *merge([tube(smooth_path([(x, -.440, .684), (x + .01, -.405, .692), (x + .04, -.372, .64), (x + .09, -.360, .54)], 10), .0062, 12) for x in (-.275, -.155)]), M['rubber'], C)
    obj('Fuse box', *xform(rbox((.150, .090, .070), .010, 3), T((.235, -.505, .755))), M['black_plastic'], C)
    obj('Coolant bottle', *xform(rbox((.120, .075, .150), .022, 5), T((.300, .500, .690))), M['bottle'], C)
    obj('Coolant cap', *xform(lathe([(.0001, .016), (.018, .016), (.021, .012), (.021, 0)], 32), T((.300, .500, .764)) @ Matrix.Rotation(math.pi / 2, 4, 'X')), M['black_satin'], C, smooth=30)
    obj('Oil catch can', *xform(lathe([(.0001, .150), (.030, .150), (.034, .146), (.034, .004), (.030, 0), (.0001, 0)], 40), T((.345, .400, .640)) @ Matrix.Rotation(math.pi / 2, 4, 'X')), M['titanium'], C, smooth=30)
    hose('Breather hose', [(.345, .400, .800), (.330, .330, .820), (.250, .180, .800), (.220, .100, .742)], .0085, M['rubber'], C, M, False)
    loom = [[(.44, -.20, .78), (.38, -.10, .775), (.30, -.045, .765), (X0 + .02, -.030, .752)], [(.44, -.30, .74), (.30, -.33, .72), (.05, -.345, .70), (-.22, -.340, .66), (-.33, -.375, .58)],
            [(.44, .24, .76), (.40, .19, .765), (.33, .10, .762)], [(-.60, .30, .66), (-.50, .47, .67), (-.20, .52, .66)]]
    obj('Wiring loom', *merge([tube(smooth_path(p, 12), r, 12) for p, r in zip(loom, (.0085, .0100, .0070, .0070))]), M['rubber'], C)
    obj('Subframe', *merge([tube([(-.20, s * .30, .235), (.30, s * .30, .235)], .026, 14) for s in (1, -1)] + [tube([(x, -.42, .240), (x, .42, .240)], .024, 14, up=(1, 0, 0)) for x in (-.16, .24)]), M['black_satin'], C)


def build(M, coll):
    block(M, coll)
    intake(M, coll)
    exhaust_side(M, coll)
    bay(M, coll)
