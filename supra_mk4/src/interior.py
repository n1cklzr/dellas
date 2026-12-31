"""Left-hand-drive cabin: wraparound dash, bucket seats, controls."""
import math
import numpy as np
import bpy
from mathutils import Matrix
import surface as S
import body as B
from geo import (obj, lathe, merge, xform, frame, rbox, tube, sweep, circle, smooth_path, sdf_mesh, sd_box,
                 sd_capsule, sd_ellipsoid, rot)
from surface import smin, smax

DY = -.365                                   # driver's centre line
STACK = np.array(Matrix.Translation((1.045, -.005, .690)) @ Matrix.Rotation(math.radians(-14), 4, 'Z')
                 @ Matrix.Rotation(math.radians(-22), 4, 'Y'))       # centre stack faces the driver


def text(s, size, M44, mat, coll, ext=.0004, name='Lettering'):
    cu = bpy.data.curves.new(name, 'FONT')
    cu.body, cu.size, cu.extrude, cu.align_x, cu.align_y = s, size, ext, 'CENTER', 'CENTER'
    o = bpy.data.objects.new(name, cu)
    coll.objects.link(o)
    o.matrix_world = Matrix([list(map(float, r)) for r in np.array(M44)])
    cu.materials.append(mat)
    return o


def seat(M, coll, cy, name):
    tilt, lean = rot('Y', -9), rot('Y', 21)

    def fn(p):
        q = p - np.array([1.50, cy, .400])
        a = np.abs(q[..., 1])
        s = np.stack([q[..., 0], a, q[..., 2]], -1)
        cu = sd_box(s, (0, 0, 0), (.255, .235, .070), .055, tilt)
        cu = cu + .010 * np.exp(-(a / .13)**2) * (q[..., 2] > 0)
        cu = smin(cu, sd_capsule(s, (-.17, .205, .085), (.17, .215, .045), .052), .045)
        b0 = np.array([.235, 0, .02])
        r = (s - b0) @ lean
        bk = sd_box(r, (0, 0, .305), (.055, .215, .305), .05)
        bk = np.maximum(bk, a - (.250 - .20 * np.maximum(r[..., 2] - .30, 0)))
        bk = bk + .012 * np.exp(-(a / .13)**2) * (r[..., 0] < 0)
        bol = sd_capsule(r, (-.062, .205, .12), (-.050, .195, .40), .050)
        bk = smin(bk, bol, .055)
        d = smin(cu, bk, .035)
        head = sd_box(r, (-.008, 0, .715), (.042, .125, .068), .04)
        d = np.minimum(d, head)
        # stitched seams either side of the inserts, and flutes across them
        seam = np.exp(-((a - .150) / .0065)**2) * (r[..., 2] < .56)
        flute = np.exp(-((((np.where(r[..., 2] > .10, r[..., 2], q[..., 0]) / .075) % 1) - .5) * .075 / .006)**2) * (a < .145) * (r[..., 2] < .54)
        return d + .0045 * seam + .0030 * flute
    v, f, n = sdf_mesh(fn, (1.16, cy - .30, .28), (2.06, cy + .30, 1.24), .0075)
    o = obj(name, v, f, M['leather'], coll, normals=n)
    o.data.materials.append(M['leather_insert'])
    c = v[f].mean(1)
    nn = n[f].mean(1)
    q = c - np.array([1.50, cy, .400])
    ins = (np.abs(q[:, 1]) < .150) & ((nn[:, 2] > .4) & (q[:, 2] < .2) & (q[:, 0] < .22) | (nn[:, 0] < -.4) & (q[:, 2] > .08) & (c[:, 2] < .99) & (q[:, 0] > .1))
    o.data.polygons.foreach_set('material_index', ins.astype(np.int32))
    posts = [tube([(1.985, cy + s * .055, 1.020), (2.010, cy + s * .055, 1.085)], .006, 12, up=(0, 1, 0)) for s in (-1, 1)]
    rails = [xform(rbox((.52, .035, .03), .006, 2), Matrix.Translation((1.52, cy + s * .19, .285))) for s in (-1, 1)]
    obj(name + ' hardware', *merge(posts + rails), M['chrome_dark'], coll)
    # belt from the B pillar to the buckle
    s = 1 if cy > 0 else -1
    pts = smooth_path([(2.05, s * .655, 1.055), (1.98, s * .640, .90), (1.96, s * .655, .60), (1.93, s * .66, .32)])
    obj(name + ' belt', *sweep(pts, np.array([(-.023, -.0007), (.023, -.0007), (.023, .0007), (-.023, .0007)]), up=(0, 1, 0)), M['belt'], coll)
    obj(name + ' buckle', *xform(rbox((.045, .022, .075), .008, 3), Matrix.Translation((1.76, cy - s * .245, .475)) @ Matrix.Rotation(.3, 4, 'Y')), M['dash_soft'], coll)


def dashboard(M, coll):
    Si = np.linalg.inv(STACK)

    def fn(p):
        x, y, z = p[..., 0], p[..., 1], p[..., 2]
        # main roll, falling away toward the passenger and scooped above the knees
        drop = .030 * S.step(.10, .55, y)
        main = sd_box(p - np.stack([0 * x, 0 * x, -drop], -1), (.825, 0, .775), (.205, .715, .115), .075)
        shelf = sd_box(p, (.930, .40, .675), (.135, .310, .045), .040)
        d = smin(main, shelf, .05)
        knee = sd_ellipsoid(p, (1.13, .40, .545), (.16, .36, .10))
        d = smax(d, -knee, .03)
        # instrument hood
        hood = sd_ellipsoid(p, (.985, DY, .822), (.178, .262, .124))
        d = smin(d, hood, .05)
        well = sd_box(p, (1.130, DY, .826), (.105, .200, .070), .055)
        d = smax(d, -well, .034)
        d = np.maximum(d, x - 1.125 + .35 * np.maximum(z - .86, 0) - .10 * np.maximum(.80 - z, 0))
        # driver's lower panel, open for the legs
        low = sd_box(p, (.955, DY, .660), (.110, .330, .070), .035)
        d = smin(d, low, .03)
        # centre stack turned toward the driver, flowing into the tunnel
        q = p @ Si[:3, :3].T + Si[:3, 3]
        st = sd_box(q, (-.115, 0, -.035), (.115, .148, .205), .030)
        d = smin(d, st, .055)
        face = sd_box(q, (.074, 0, -.012), (.078, .118, .152), .010)
        d = smax(d, -face, .020)
        tun = sd_box(p, (1.50, 0, .395), (.62, .115, .110), .045)
        tun = smax(tun, z - .470 + .05 * S.step(1.1, 1.5, x), .03)
        d = smin(d, tun, .06)
        arm = sd_box(p, (1.90, 0, .500), (.170, .088, .062), .032)
        return np.minimum(d, arm)
    v, f, n = sdf_mesh(fn, (.58, -.76, .26), (2.18, .76, .97), .0072)
    obj('Dashboard and console', v, f, M['dash'], coll, normals=n)


def stack_controls(M, coll):
    T = lambda y, z, x=0.: STACK @ np.array(Matrix.Translation((x, y, z)))
    dark = [xform(rbox((.012, .218, .128), .004, 2), T(0, -.048))]
    obj('Stack fascia', *merge(dark), M['black_satin'], coll)
    # two vents with slats
    for y in (-.055, .055):
        obj('Vent', *xform(rbox((.010, .096, .060), .010, 3), T(y, .100, -.001)), M['void'], coll)
        slats = [xform(rbox((.012, .088, .0030), .001, 1), T(y, .100 + k * .0115, .003)) for k in range(-2, 3)]
        slats += [xform(rbox((.004, .003, .050), .001, 1), T(y + k * .022, .100, .0005)) for k in range(-1, 2)]
        obj('Vent slats', *merge(slats), M['dash_soft'], coll, smooth=30)
    # radio: screen, buttons, volume knob
    obj('Radio screen', *xform(rbox((.006, .120, .026), .002, 2), T(.012, -.012, .005)), M['screen'], coll)
    btn = [xform(rbox((.008, .0165, .0085), .0018, 2), T(-.046 + k * .0212, -.040, .006)) for k in range(6)]
    btn += [xform(rbox((.008, .0165, .0085), .0018, 2), T(-.046 + k * .0212, -.054, .006)) for k in range(6)]
    obj('Radio buttons', *merge(btn), M['dash_soft'], coll, smooth=30)
    text('FM 88.8', .0150, T(.012, -.012, .0086) @ np.array(Matrix.Rotation(math.pi / 2, 4, 'Z') @ Matrix.Rotation(math.pi / 2, 4, 'X')), M['dial_ink'], coll, name='Radio readout')
    knob = lathe([(.0001, .020), (.0110, .020), (.0128, .0185), (.0135, .004), (.0155, 0)], 40)
    out = np.array(Matrix.Rotation(-math.pi / 2, 4, 'Z'))
    for y, z, k in ((-.082, -.022, .8), (-.066, -.090, 1.05), (0, -.090, 1.05), (.066, -.090, 1.05)):
        obj('Knob', *xform(knob, T(y, z, .006) @ out @ np.diag([k, 1, k, 1])), M['dash_soft'], coll, smooth=35)
        obj('Knob ring', *xform(lathe([(.0165, 0), (.0172, .0025), (.0185, .0025), (.0190, 0)], 40), T(y, z, .006) @ out @ np.diag([k, 1, k, 1])), M['chrome_dark'], coll)
        obj('Knob pointer', *xform(rbox((.0012, .0016, .009), .0004, 1), T(y, z + .005 * k, .0265)), M['dial_ink'], coll)


def gauges(M, coll):
    """Three dials: tachometer in the middle, speedometer right, fluids left."""
    face = Matrix.Translation((1.032, DY, .822)) @ Matrix.Rotation(math.radians(-12), 4, 'Y')
    G = np.array(face)
    # local frame: +X toward the driver, Y across, Z up
    obj('Gauge panel', *xform(rbox((.006, .420, .150), .002, 2), G @ np.array(Matrix.Translation((-.004, 0, 0)))), M['dial'], coll)
    spin = np.array(Matrix.Rotation(-math.pi / 2, 4, 'Z'))
    upright = np.array(Matrix.Rotation(math.pi / 2, 4, 'Z') @ Matrix.Rotation(math.pi / 2, 4, 'X'))

    def dial(y, r, marks, minor, val, label, a0=225, a1=-45):
        C = G @ np.array(Matrix.Translation((.001, y, 0)))
        obj('Dial bezel', *xform(lathe([(r, -.002), (r * 1.01, .010), (r * 1.06, .012), (r * 1.10, .004), (r * 1.10, -.002)], 72), C @ spin), M['chrome_dark'], coll)
        ang = lambda u: math.radians(a0 + (a1 - a0) * u)
        tick = []
        n = (len(marks) - 1) * minor
        for i in range(n + 1):
            a, big = ang(i / n), i % minor == 0
            L = r * (.13 if big else .07)
            R = Matrix.Translation((0, math.cos(a) * (r * .95 - L / 2), math.sin(a) * (r * .95 - L / 2))) @ Matrix.Rotation(a, 4, 'X')
            tick.append(xform(rbox((.0010, L, .0014 if big else .0008), .0002, 1), C @ np.array(R)))
        obj('Dial ticks', *merge(tick), M['dial_ink'], coll, smooth=None)
        for i, m in enumerate(marks):
            a = ang(i / (len(marks) - 1))
            text(str(m), r * .17, C @ np.array(Matrix.Translation((.0006, math.cos(a) * r * .68, math.sin(a) * r * .68))) @ upright, M['dial_ink'], coll, .0002, 'Dial number')
        text(label, r * .11, C @ np.array(Matrix.Translation((.0006, 0, -r * .42))) @ upright, M['dial_ink'], coll, .0002, 'Dial label')
        a = ang(val)
        R = np.array(Matrix.Translation((.005, 0, 0)) @ Matrix.Rotation(a, 4, 'X') @ Matrix.Translation((0, r * .33, 0)))
        obj('Needle', *xform(rbox((.0016, r * .98, .0022), .0006, 1), C @ R), M['needle'], coll)
        obj('Needle hub', *xform(lathe([(.0001, .009), (r * .10, .0085), (r * .115, .006), (r * .115, 0)], 32), C @ spin), M['black_satin'], coll)
    dial(0, .0515, [0, 1, 2, 3, 4, 5, 6, 7, 8], 5, .11, 'x1000 rpm')
    dial(.114, .0475, [0, 20, 40, 60, 80, 100, 120, 140, 160, 180], 4, 0, 'mph')
    dial(-.108, .0420, ['E', '', 'F'], 4, .72, 'fuel', 200, -20)
    text('C                H', .0070, G @ np.array(Matrix.Translation((.0018, -.108, -.034))) @ upright, M['dial_ink'], coll, .0002, 'Temp marks')


def steering(M, coll, kit=False):
    c = np.array([1.205, DY, .775])
    T = Matrix.Translation(c) @ Matrix.Rotation(math.radians(-24), 4, 'Y')          # wheel plane normal = local X
    a = np.linspace(0, 2 * np.pi, 120, endpoint=False)

    def fn(p):
        x, y, z = p[..., 0], p[..., 1], p[..., 2]
        r, th = np.hypot(y, z), np.arctan2(z, y)
        grip = .0150 + .0022 * (np.exp(-((th - .75) / .22)**2) + np.exp(-((th - 2.39) / .22)**2))
        d = np.hypot(r - .181, x) - grip
        d = d + .0008 * np.exp(-(((th * 181 / 12) % 1 - .5) * 12 / 2.5)**2) * 0
        pad = sd_box(p, (-.018, 0, -.006), (.026, .066, .058), .024)
        pad = smax(pad, np.abs(y) - .072 + .25 * np.maximum(-z, 0), .02)
        for t in (0.10, math.pi - .10, -math.pi / 2):
            e = np.array([0, math.cos(t), math.sin(t)])
            s = sd_capsule(p * [1.5, 1, 1], np.array([-.030, 0, 0]) + e * .04, np.array([-.004, 0, 0]) + e * .176, .0165 if t > -1 else .0145)
            pad = smin(pad, s, .022)
        return smin(d, pad, .008)
    TT = np.array(T)
    if not kit:                                  # the wide-body cabin brings its own wheel
        v, f, n = sdf_mesh(fn, (-.075, -.21, -.21), (.04, .21, .21), .0040)
        vv, ff = xform((v, f), TT)
        obj('Steering wheel', vv, ff, M['leather'], coll, normals=n @ TT[:3, :3].T)
        obj('Horn pad seam', *xform(sweep(np.stack([0 * a + .0075, .046 * np.cos(a) * (1 + .10 * np.cos(2 * a)), -.006 + .038 * np.sin(a)], 1), circle(.0008, 6), up=(1, 0, 0), closed=True), TT), M['void'], coll)
    col = xform(rbox((.16, .078, .078), .026, 4), TT @ np.array(Matrix.Translation((-.115, 0, 0))))
    obj('Column shroud', *col, M['dash_soft'], coll)
    for s in (-1, 1):
        st = tube([(-.075, s * .03, .012), (-.070, s * .125, .024)], .0058, 14, up=(1, 0, 0))
        tip = tube([(-.070, s * .108, .0225), (-.0695, s * .150, .0275)], .0088, 14, up=(1, 0, 0))
        obj('Column stalk', *xform(merge([st, tip]), TT), M['dash_soft'], coll)


def controls(M, coll):
    # six-speed lever and gaiter
    g = lathe([(.052, 0), (.050, .006), (.043, .018), (.041, .024), (.031, .038), (.029, .044), (.018, .058), (.010, .066)], 40)
    obj('Gear gaiter', *xform(g, frame((1.33, -.018, .430), (0, 0, 1), up=(1, 0, 0))), M['leather'], coll)
    obj('Gear lever', *tube([(1.33, -.018, .48), (1.322, -.020, .565)], .0055, 14, up=(0, 1, 0)), M['chrome'], coll)
    obj('Gear knob', *xform(lathe([(.0001, .046), (.012, .045), (.0205, .037), (.0225, .024), (.017, .008), (.011, 0), (.0001, 0)], 40), frame((1.322, -.020, .552), (-.08, 0, 1), up=(1, 0, 0))), M['leather'], coll)
    obj('Gear surround', *xform(lathe([(.052, 0), (.056, .005), (.064, .004), (.066, -.004)], 48), frame((1.33, -.018, .430), (0, 0, 1), up=(1, 0, 0))), M['chrome_dark'], coll)
    obj('Handbrake', *tube([(1.70, -.068, .445), (1.50, -.068, .492)], .0125, 16, up=(0, 1, 0)), M['leather'], coll)
    obj('Handbrake button', *tube([(1.50, -.068, .492), (1.485, -.068, .4955)], .0075, 14, up=(0, 1, 0)), M['chrome'], coll)
    for y, w in ((-.255, .052), (-.350, .058), (-.450, .058)):
        obj('Pedal', *xform(rbox((.012, w, .075 if y < -.3 else .150), .004, 2), Matrix.Translation((.830, y, .360)) @ Matrix.Rotation(-.45, 4, 'Y')), M['alu'], coll)
        obj('Pedal arm', *tube([(.80, y, .40), (.76, y, .58)], .007, 10, up=(0, 1, 0)), M['iron'], coll)
    # mirror and visors
    obj('Interior mirror', *xform(rbox((.026, .215, .058), .020, 5), Matrix.Translation((1.195, 0, 1.115)) @ Matrix.Rotation(-.12, 4, 'Z')), M['black_satin'], coll)
    obj('Interior mirror glass', *xform(rbox((.003, .195, .044), .0014, 1), Matrix.Translation((1.2085, 0, 1.115)) @ Matrix.Rotation(-.12, 4, 'Z')), M['mirror'], coll)
    obj('Interior mirror stem', *tube([(1.19, 0, 1.135), (1.165, 0, 1.180)], .007, 12, up=(0, 1, 0)), M['black_satin'], coll)
    for y in (-.31, .31):
        obj('Sun visor', *xform(rbox((.125, .30, .014), .006, 3), Matrix.Translation((1.395, y, 1.163)) @ Matrix.Rotation(-.18, 4, 'Y')), M['headliner'], coll)


def height_patch(x, z, yfn):
    X, Z = np.meshgrid(x, z, indexing='ij')
    Y = yfn(X, Z)
    v = np.stack([X, Y, Z], -1).reshape(-1, 3)
    m = len(z)
    f = [(i * m + j, i * m + j + 1, (i + 1) * m + j + 1, (i + 1) * m + j) for i in range(len(x) - 1) for j in range(m - 1)]
    return v, f


def panels_and_floor(M, coll):
    def card(X, Z):
        y = S.side_w(X, np.minimum(Z, .74)) - .105 - .22 * np.maximum(Z - .74, 0)
        u = (Z - (.615 + .05 * (X - 1.2))) / .040
        arm = np.exp(-u**4) * S.step(.95, 1.15, X) * (1 - S.step(1.80, 1.92, X))
        pocket = np.exp(-((Z - .37) / .05)**4) * S.step(.80, .90, X) * (1 - S.step(1.55, 1.68, X))
        return y - .060 * arm - .028 * pocket
    card_v, card_f = height_patch(np.linspace(.64, 2.02, 110), np.linspace(.25, .905, 64), card)

    def quarter(X, Z):
        d = np.hypot(X - 2.55, Z - .333)
        y = S.side_w(X, np.minimum(Z, .74)) - .115 - .35 * np.maximum(Z - .74, 0)
        return np.where(d < .40, np.minimum(y, .50 + .5 * np.maximum(d - .34, 0) / .06 * .3), y)
    q_v, q_f = height_patch(np.linspace(2.00, 3.12, 80), np.linspace(.40, .915, 48), quarter)
    for s in (1, -1):
        m = np.array([1, s, 1.0])
        obj('Door card', card_v * m, card_f if s < 0 else [t[::-1] for t in card_f], M['dash'], coll, smooth=60)
        # padded ledge closing the gap between the trim tops and the glass
        for nm, vv, nz in (('Door top', card_v, 64), ('Quarter ledge', q_v, 48)):
            e = vv[nz - 1::nz]
            e = e[(e[:, 0] > .84) & (e[:, 0] < 2.62)]
            path = np.stack([e[:, 0], (e[:, 1] + .004), np.full(len(e), .884)], 1) * m
            obj(nm, *sweep(path, np.array([(-.046, -.010), (.040, -.012), (.046, 0), (.034, .010), (-.036, .010), (-.050, 0)])), M['dash'], coll, smooth=60)
        obj('Quarter trim', q_v * m, q_f if s < 0 else [t[::-1] for t in q_f], M['dash'], coll, smooth=60)
        obj('Door pull', *tube(smooth_path([(1.22, s * .672, .672), (1.26, s * .640, .690), (1.42, s * .640, .700), (1.46, s * .672, .684)]), .009, 14, up=(0, 0, 1)), M['dash_soft'], coll)
        obj('Inner handle', *xform(rbox((.075, .010, .022), .004, 3), Matrix.Translation((1.04, s * .705, .745))), M['chrome_dark'], coll)
        obj('Speaker', *xform(lathe([(.0001, .003), (.06, .004), (.068, .006), (.074, .002), (.076, -.004)], 48), frame((.93, s * .742, .43), (0, -s, 0), up=(1, 0, 0))), M['black_plastic'], coll, smooth=20)
    # stepped floor: footwell, rear footwell, seat base, load deck
    prof = [(.60, .62), (.66, .36), (.78, .262), (1.98, .250), (2.08, .330), (2.24, .400), (2.30, .56), (3.40, .640), (3.44, .90)]
    v, f = [], []
    for x, z in prof:
        w = .50 if x > 2.24 else .74
        v += [(x, -w, z), (x, w, z)]
    for i in range(len(prof) - 1):
        f.append((i * 2, i * 2 + 1, i * 2 + 3, i * 2 + 2))
    obj('Carpet', v, f, M['carpet'], coll, smooth=20)

    # small rear bench
    def rear(p):
        a = np.abs(p[..., 1])
        s = np.stack([p[..., 0], a, p[..., 2]], -1)
        d = sd_box(s, (2.22, .275, .475), (.17, .205, .065), .05, rot('Y', -10))
        d = smin(d, sd_box(s, (2.455, .275, .690), (.050, .205, .190), .045, rot('Y', 24)), .03)
        return d + .004 * np.exp(-((a - .275) / .007)**2)
    v, f, n = sdf_mesh(rear, (2.0, -.52, .37), (2.62, .52, .92), .0095)
    obj('Rear bench', v, f, M['leather'], coll, normals=n)
    # headliner under the roof skin
    xs, ys = np.linspace(1.30, 2.06, 40), np.linspace(-.50, .50, 41)
    v = [(x, y, float(B.on_top(x, abs(y))[2]) - .026 - .03 * (abs(y) / .5)**6) for x in xs for y in ys]
    f = [(i * 41 + j, i * 41 + j + 1, (i + 1) * 41 + j + 1, (i + 1) * 41 + j) for i in range(39) for j in range(40)]
    obj('Headliner', v, f, M['headliner'], coll)


def build(M, coll, kit=False):
    dashboard(M, coll)
    stack_controls(M, coll)
    gauges(M, coll)
    steering(M, coll, kit)
    controls(M, coll)
    if not kit:
        seat(M, coll, DY, 'Driver seat')
        seat(M, coll, -DY, 'Passenger seat')
    panels_and_floor(M, coll)
