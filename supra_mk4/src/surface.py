"""Outer body of the car as one implicit surface, F(x, y, z) = 0.

The lower body is the smooth intersection of a hood/deck height field, a side
width field and nose/tail plan curves; the cabin is a second solid blended on
top of it. Working with a function instead of a control cage gives exact
normals everywhere, so panels can be cut anywhere without disturbing the
reflections.
"""
import numpy as np
from spec import WHEELBASE, TYRE_F, TYRE_R


# --------------------------------------------------------------- 1D curves
class Curve:
    """C1 monotone-ish cubic through (t, value) points (Catmull-Rom tangents,
    limited so flat stretches do not overshoot)."""

    def __init__(self, pts):
        p = np.array(pts, float)
        self.t, self.v = p[:, 0], p[:, 1]
        h = np.diff(self.t)
        s = np.diff(self.v) / h
        m = np.empty_like(self.v)
        m[1:-1] = (s[:-1] * h[1:] + s[1:] * h[:-1]) / (h[1:] + h[:-1])
        m[0], m[-1] = s[0], s[-1]
        for i in range(1, len(m) - 1):
            if s[i - 1] * s[i] <= 0:
                m[i] *= 0.25
            else:
                lim = 3 * min(abs(s[i - 1]), abs(s[i]))
                m[i] = np.clip(m[i], -lim, lim)
        self.m = m

    def __call__(self, t):
        t = np.asarray(t, float)
        i = np.clip(np.searchsorted(self.t, t) - 1, 0, len(self.t) - 2)
        h = self.t[i + 1] - self.t[i]
        u = np.clip((t - self.t[i]) / h, 0, 1)
        u2, u3 = u * u, u * u * u
        out = ((2 * u3 - 3 * u2 + 1) * self.v[i] + (u3 - 2 * u2 + u) * h * self.m[i]
               + (3 * u2 - 2 * u3) * self.v[i + 1] + (u3 - u2) * h * self.m[i + 1])
        lo, hi = t < self.t[0], t > self.t[-1]
        out = np.where(lo, self.v[0] + (t - self.t[0]) * self.m[0], out)
        return np.where(hi, self.v[-1] + (t - self.t[-1]) * self.m[-1], out)


def smax(a, b, k):
    h = np.maximum(k - np.abs(a - b), 0) / np.maximum(k, 1e-9)
    return np.maximum(a, b) + h * h * h * k / 6


def smin(a, b, k):
    return -smax(-a, -b, k)


def step(a, b, t):
    u = np.clip((t - a) / (b - a), 0, 1)
    return u * u * u * (u * (6 * u - 15) + 10)


def bump(t, c, w):
    return np.exp(-((t - c) / w) ** 2)


# ------------------------------------------------------- lower body curves
# hood / deck height on the centre line and at the fender crest
Z_MID = Curve([(-0.93, .575), (-0.85, .620), (-0.74, .672), (-0.50, .748), (-0.20, .818), (0.10, .872),
               (0.42, .915), (0.70, .925), (1.60, .925), (2.60, .94), (3.05, .945), (3.33, .936),
               (3.50, .926), (3.60, .918)])
Z_CREST = Curve([(-0.93, .545), (-0.80, .600), (-0.62, .672), (-0.40, .745), (-0.15, .800), (0.10, .832),
                 (0.40, .858), (0.80, .872), (1.30, .880), (1.80, .895), (2.20, .918), (2.55, .938),
                 (2.90, .944), (3.20, .936), (3.45, .918), (3.60, .900)])
# lateral position of the crest
Y_CREST = Curve([(-0.93, .60), (-0.60, .655), (-0.2, .705), (0.2, .735), (0.8, .755), (1.5, .765),
                 (2.2, .765), (2.6, .755), (3.1, .72), (3.6, .66)])
# half width at the widest height, and how the side falls away above / below
W_MAX = Curve([(-0.95, .850), (-0.60, .886), (-0.30, .900), (0.0, .900), (0.35, .888), (0.80, .866),
               (1.40, .868), (1.90, .876), (2.30, .895), (2.55, .9055), (2.85, .900), (3.20, .868),
               (3.60, .800)])
Z_WIDE = Curve([(-0.93, .46), (0.0, .52), (0.8, .60), (1.6, .62), (2.55, .60), (3.6, .58)])
TUMBLE = Curve([(-0.93, .30), (0.0, .34), (0.8, .42), (1.6, .46), (2.55, .50), (3.6, .42)])
UNDER = Curve([(-0.93, .20), (0.0, .10), (0.8, .22), (1.8, .22), (2.6, .16), (3.6, .30)])
Z_SILL = Curve([(-0.93, .165), (-0.5, .168), (0.4, .178), (1.2, .184), (2.2, .195), (3.0, .222), (3.6, .240)])

# ------------------------------------------------------------- cabin curves
Z_ROOF = Curve([(0.30, .840), (0.52, .945), (0.72, 1.030), (0.95, 1.117), (1.15, 1.182), (1.35, 1.234),
                (1.60, 1.270), (1.78, 1.275), (2.00, 1.263), (2.25, 1.228), (2.55, 1.162), (2.85, 1.078),
                (3.10, 1.000), (3.33, .925), (3.55, .850)])
Y_BELT = Curve([(0.30, .700), (0.60, .735), (1.0, .760), (1.6, .772), (2.1, .765), (2.5, .735),
                (2.9, .680), (3.3, .600), (3.6, .54)])
# inward lean of the side glass, dy/dz above the belt
LEAN = Curve([(0.3, .50), (1.0, .60), (1.7, .64), (2.3, .72), (2.8, .80), (3.4, .85)])

ARCH_F = (0.0, TYRE_F['od'] / 2 + .012, .347)
ARCH_R = (WHEELBASE, TYRE_R['od'] / 2 + .015, .349)


def top_z(x, y):
    """Hood and rear deck height field."""
    a = np.abs(y)
    zc, zm, yc = Z_CREST(x), Z_MID(x), Y_CREST(x)
    s = a / yc
    z = zm + (zc - zm) * (s * s * (3 - 2 * np.clip(s, 0, 1.0)))
    # raised centre section of the hood, with the two creases that run to the pillars
    hood = step(-0.80, -0.30, x) * (1 - step(0.45, 0.62, x))
    line = .30 + .13 * step(-0.8, 0.5, x)
    z = z + hood * .012 * (1 - step(line - .035, line + .055, a))
    # fender crowns over the front wheels
    z = z + .022 * bump(x, 0.02, .36) * bump(a, .70, .13)
    # beyond the crest the skin drops away quickly
    over = np.maximum(a - yc, 0)
    return z - 1.5 * over ** 2 / .12


def side_w(x, z):
    """Half width of the body side at height z."""
    w, zw = W_MAX(x), Z_WIDE(x)
    up, dn = np.maximum(z - zw, 0), np.maximum(zw - z, 0)
    w = w - TUMBLE(x) * up ** 2 - UNDER(x) * dn ** 2
    # soft muscular flares round both arches
    for (cx, cz, r), amp in ((ARCH_F, .010), (ARCH_R, .012)):
        d = np.hypot(x - cx, z - cz) - r
        w = w + amp * np.exp(-np.maximum(d, 0) / .075) * step(-.20, .06, z - cz + .16)
    # the door skin is drawn in low down and deepens toward the side intake
    mid = step(0.55, 1.75, x) * (1 - step(1.955, 2.03, x))
    w = w - .040 * mid * bump(z, .475, .125)
    # rocker flare
    w = w + .014 * bump(z, .215, .05) * step(.40, .60, x) * (1 - step(2.05, 2.20, x))
    return w


def nose_x(y, z):
    """Front limit of the body: plan curve swept over the bumper profile."""
    a = np.abs(y)
    plan = -.925 + .150 * (a / .62) ** 2.2 + .95 * np.maximum(a - .56, 0) ** 1.6
    dz = z - .43
    prof = np.where(dz > 0, 1.5 * dz ** 2 + 6 * np.maximum(dz - .12, 0) ** 2.4, .9 * dz ** 2)
    chin = .075 * step(.245, .165, z)
    return plan + prof + chin


def tail_x(y, z):
    a = np.abs(y)
    plan = 3.590 - .100 * (a / .62) ** 2.3 - 1.0 * np.maximum(a - .58, 0) ** 1.6
    # bumper shelf at z=.62, lamp panel leaning forward above it, spoiler lip
    prof = -.030 * step(.600, .665, z) - .13 * np.maximum(z - .66, 0) + .016 * bump(z, .905, .035)
    low = -1.6 * np.maximum(.42 - z, 0) ** 2
    return plan + prof + low


def lower(x, y, z):
    a = np.abs(y)
    top = (z - top_z(x, y)) * .93
    side = (a - side_w(x, z)) * .97
    nose = (nose_x(y, z) - x) * .92
    tail = (x - tail_x(y, z)) * .97
    # big plan-view radii at the corners, tighter ones over the top edges
    wall = smax(smax(side, nose, .30), tail, .22)
    k_sh = .10 + .06 * step(2.0, 2.6, x) + .06 * (1 - step(-.75, .1, x)) - .10 * step(3.25, 3.50, x)
    f = smax(top, wall, k_sh)
    return smax(f, Z_SILL(x) - z, .030)


def cabin(x, y, z):
    a = np.abs(y)
    crown = .055 + .05 * step(1.6, .6, x)
    roof = (z - (Z_ROOF(x) - crown * (a / .60) ** 2.2)) * .90
    up, dn = np.maximum(z - .90, 0), np.maximum(.90 - z, 0)
    side = (a - (Y_BELT(x) - LEAN(x) * up - .30 * up ** 2 - .8 * dn)) * .86
    f = smax(roof, side, .085)
    # the cabin only exists above the beltline and ahead of the tail
    f = smax(f, .74 - z, .05)
    return smax(f, x - 3.46, .05)


def F(x, y, z):
    k = .030 + .16 * step(2.0, 2.75, x)
    return smin(lower(x, y, z), cabin(x, y, z), k)


def normal(p, h=6e-4):
    x, y, z = p[..., 0], p[..., 1], p[..., 2]
    n = np.stack([F(x + h, y, z) - F(x - h, y, z),
                  F(x, y + h, z) - F(x, y - h, z),
                  F(x, y, z + h) - F(x, y, z - h)], -1)
    return n / np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-12)


# ------------------------------------------------------------------ meshing
def _solve(q, d, tmax=1.6, n=90):
    """Outermost zero of F along q + t d (vectorised march + bisection)."""
    ts = np.linspace(0, tmax, n)
    last = np.zeros(len(q))
    for t in ts:
        p = q + d * t
        inside = F(p[:, 0], p[:, 1], p[:, 2]) < 0
        last = np.where(inside, t, last)
    lo, hi = last, last + ts[1]
    for _ in range(34):
        m = (lo + hi) / 2
        p = q + d * m[:, None]
        inside = F(p[:, 0], p[:, 1], p[:, 2]) < 0
        lo, hi = np.where(inside, m, lo), np.where(inside, hi, m)
    return q + d * ((lo + hi) / 2)[:, None]


def build_half(res=.011):
    """Half shell (y >= 0) as (verts, quads, normals). Box topology: nose, side,
    tail and top patches share their edges, the underside stays open."""
    x0, x1, yw, z0, z1 = -.90, 3.56, .86, .150, 1.02
    nx, ny, nz = int((x1 - x0) / res), int(yw / res), int((z1 - z0) / res)
    xs, ys, zs = np.linspace(x0, x1, nx + 1), np.linspace(0, yw, ny + 1), np.linspace(z0, z1, nz + 1)
    index, pts, quads = {}, [], []

    def vid(i, j, k):
        key = (i, j, k)
        if key not in index:
            index[key] = len(pts)
            pts.append((xs[i], ys[j], zs[k]))
        return index[key]

    for i in range(nx):
        for k in range(nz):                                    # side
            quads.append((vid(i, ny, k), vid(i, ny, k + 1), vid(i + 1, ny, k + 1), vid(i + 1, ny, k)))
        for j in range(ny):                                    # top
            quads.append((vid(i, j, nz), vid(i + 1, j, nz), vid(i + 1, j + 1, nz), vid(i, j + 1, nz)))
    for j in range(ny):
        for k in range(nz):
            quads.append((vid(0, j, k), vid(0, j, k + 1), vid(0, j + 1, k + 1), vid(0, j + 1, k)))      # nose
            quads.append((vid(nx, j, k), vid(nx, j + 1, k), vid(nx, j + 1, k + 1), vid(nx, j, k + 1)))  # tail
    P = np.array(pts)
    # shrink every box point toward a central bar to get its ray origin
    Q = np.empty_like(P)
    Q[:, 0] = -.25 + (P[:, 0] - x0) / (x1 - x0) * 3.20
    Q[:, 1] = P[:, 1] * .38
    Q[:, 2] = np.where(P[:, 2] < .52, P[:, 2], .52 + (P[:, 2] - .52) * .22)
    Q[:, 2] = np.maximum(Q[:, 2], .24 + (P[:, 2] - z0) * .5 * (P[:, 2] < .4))
    D = P - Q
    D /= np.linalg.norm(D, axis=1, keepdims=True)
    V = _solve(Q, D)
    V[P[:, 1] == 0, 1] = 0
    N = normal(V)
    N[P[:, 1] == 0, 1] = 0
    N /= np.linalg.norm(N, axis=1, keepdims=True)
    return V, np.array(quads), N
