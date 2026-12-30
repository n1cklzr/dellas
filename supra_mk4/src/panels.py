"""Cut the smooth shell into real panels.

A panel outline is a signed distance field (negative inside) built from 2D
curves in some projection. Faces crossing the outline are split exactly on it,
new vertices are pushed back onto the surface and take the exact normal, so
every shut line follows the bodywork and reflections run across it unbroken.
"""
import numpy as np
from surface import F, normal, smax, smin


class Piece:
    """verts (n,3), normals (n,3), faces as an int array padded with -1."""

    def __init__(self, v, n, f):
        self.v, self.n = np.asarray(v, float), np.asarray(n, float)
        f = np.asarray(f, int)
        if f.shape[1] < 8:
            f = np.hstack([f, -np.ones((len(f), 8 - f.shape[1]), int)])
        self.f = f

    def compact(self):
        used = np.unique(self.f[self.f >= 0])
        m = -np.ones(len(self.v) + 1, int)
        m[used] = np.arange(len(used))
        return Piece(self.v[used], self.n[used], np.where(self.f >= 0, m[self.f], -1))

    def polys(self):
        return [tuple(int(i) for i in r if i >= 0) for r in self.f]


def clip(pc, d, project=True):
    """Part of the piece where d < 0."""
    d = np.where(np.abs(d) < 2e-5, 2e-5, d)
    neg = np.append(d < 0, True)
    ok = pc.f >= 0
    inn = neg[pc.f] | ~ok
    n_in = (inn & ok).sum(1)
    full, mixed = inn.all(1), (n_in > 0) & ~inn.all(1)
    new_v, new_n, cache, out = [], [], {}, []
    base = len(pc.v)

    def cut(i, j):
        key = (i, j) if i < j else (j, i)
        if key not in cache:
            t = d[i] / (d[i] - d[j])
            new_v.append(pc.v[i] * (1 - t) + pc.v[j] * t)
            new_n.append(pc.n[i] * (1 - t) + pc.n[j] * t)
            cache[key] = base + len(new_v) - 1
        return cache[key]

    for row in pc.f[mixed]:
        r = [int(i) for i in row if i >= 0]
        poly = []
        for a, b in zip(r, r[1:] + r[:1]):
            if d[a] < 0:
                poly.append(a)
            if (d[a] < 0) != (d[b] < 0):
                poly.append(cut(a, b))
        if len(poly) >= 3:
            out.append((poly + [-1] * 8)[:8])
    v, n = pc.v, pc.n
    if new_v:
        nv, nn = np.array(new_v), np.array(new_n)
        if project:
            y0 = np.abs(nv[:, 1]) < 1e-9
            nn = normal(nv)
            h = 5e-4
            g = (F(*(nv + nn * h).T) - F(*(nv - nn * h).T)) / (2 * h)
            nv = nv - nn * (F(*nv.T) / np.maximum(g, .2))[:, None]
            nv[y0, 1] = 0
            nn[y0, 1] = 0
        nn /= np.linalg.norm(nn, axis=1, keepdims=True)
        v, n = np.vstack([v, nv]), np.vstack([n, nn])
    f = np.vstack([pc.f[full], np.array(out, int).reshape(-1, 8)])
    return Piece(v, n, f).compact()


# ------------------------------------------------------------- 2D outlines
def spline(pts, closed=True, n=14):
    """Centripetal-ish Catmull-Rom through the points; a point given as
    (x, y, 'c') is a hard corner."""
    P = [(p[0], p[1]) for p in pts]
    hard = [len(p) > 2 for p in pts]
    P = np.array(P, float)
    m, out = len(P), []
    rng = range(m if closed else m - 1)
    for i in rng:
        b, c = P[i], P[(i + 1) % m]
        a = P[i - 1] if (closed or i > 0) else 2 * b - c
        e = P[(i + 2) % m] if (closed or i < m - 2) else 2 * c - b
        L = np.linalg.norm(c - b)
        ta = (c - a) / max(np.linalg.norm(b - a) + L, 1e-9) * L
        tb = (e - b) / max(np.linalg.norm(e - c) + L, 1e-9) * L
        if hard[i]:
            ta = c - b
        if hard[(i + 1) % m]:
            tb = c - b
        u = np.linspace(0, 1, n, endpoint=False)[:, None]
        out.append((2 * u**3 - 3 * u**2 + 1) * b + (u**3 - 2 * u**2 + u) * ta
                   + (3 * u**2 - 2 * u**3) * c + (u**3 - u**2) * tb)
    out = np.vstack(out)
    return out if closed else np.vstack([out, P[-1]])


def round_poly(pts, r, n=8):
    """Polygon with filleted corners; r is one radius or one per corner."""
    P = np.array(pts, float)
    R = np.broadcast_to(r, len(P))
    out = []
    for i in range(len(P)):
        a, b, c = P[i - 1], P[i], P[(i + 1) % len(P)]
        u, v = (a - b), (c - b)
        lu, lv = np.linalg.norm(u), np.linalg.norm(v)
        u, v = u / lu, v / lv
        half = np.arccos(np.clip(u @ v, -1, 1)) / 2
        t = min(R[i] / np.tan(half), lu * .49, lv * .49)
        p, q = b + u * t, b + v * t
        s = np.linspace(0, 1, n)[:, None]
        w = np.sin(half)
        num = (1 - s)**2 * p + 2 * s * (1 - s) * w * b + s**2 * q
        out.append(num / ((1 - s)**2 + 2 * s * (1 - s) * w + s**2))
    return np.vstack(out)


def sd_poly(p, poly):
    """Signed distance of points (n,2) to a closed polyline, negative inside."""
    p, a = np.asarray(p, float), np.asarray(poly, float)
    b = np.roll(a, -1, 0)
    best = np.full(len(p), 1e9)
    inside = np.zeros(len(p), bool)
    for s, e in zip(a, b):
        d = e - s
        L = d @ d
        if L < 1e-14:
            continue
        w = p - s
        t = np.clip((w @ d) / L, 0, 1)
        q = w - t[:, None] * d
        best = np.minimum(best, np.einsum('ij,ij->i', q, q))
        cond = (s[1] > p[:, 1]) != (e[1] > p[:, 1])
        if abs(d[1]) > 1e-14:
            inside ^= cond & (p[:, 0] < s[0] + (p[:, 1] - s[1]) * d[0] / d[1])
    return np.where(inside, -1, 1) * np.sqrt(best)


def sd_line(p, pts):
    """Signed distance to an open polyline running left to right in the first
    coordinate; negative below it."""
    c = np.asarray(pts, float)
    ext = np.vstack([c[0] + (c[0] - c[1]) * 50, c, c[-1] + (c[-1] - c[-2]) * 50])
    lo = min(ext[:, 1].min(), p[:, 1].min()) - 20
    return sd_poly(p, np.vstack([ext, [ext[-1, 0], lo], [ext[0, 0], lo]]))


# --------------------------------------------------------------- edge work
def boundary_loops(f):
    """Directed boundary edges of a padded face array, chained into loops."""
    e = {}
    for row in f:
        r = [int(i) for i in row if i >= 0]
        for a, b in zip(r, r[1:] + r[:1]):
            if (b, a) in e:
                del e[(b, a)]
            else:
                e[(a, b)] = 1
    nxt = {}
    for a, b in e:
        nxt.setdefault(a, []).append(b)
    loops = []
    while nxt:
        s = next(iter(nxt))
        cur, loop = s, [s]
        while True:
            opts = nxt.get(cur)
            if not opts:
                break
            b = opts.pop()
            if not opts:
                del nxt[cur]
            if b == s:
                break
            loop.append(b)
            cur = b
        if len(loop) > 2:
            loops.append(loop)
    return loops


def edge_return(pc, depth=.012, bevel=.0014, keep=None, direction=None):
    """Roll the free edges over and turn them inward, like a hemmed panel.
    keep(points) masks boundary points that must stay open (the centre line)."""
    v, n, f = [pc.v], [pc.n], [pc.f]
    base = len(pc.v)
    for loop in boundary_loops(pc.f):
        idx = np.array(loop)
        P, N = pc.v[idx], pc.n[idx]
        skip = np.zeros(len(idx), bool) if keep is None else keep(P)
        if skip.all():
            continue
        T = np.roll(P, -1, 0) - np.roll(P, 1, 0)
        T /= np.maximum(np.linalg.norm(T, axis=1, keepdims=True), 1e-9)
        O = np.cross(T, N)                       # points away from the panel
        O /= np.maximum(np.linalg.norm(O, axis=1, keepdims=True), 1e-9)
        for _ in range(2):
            O = O + .5 * (np.roll(O, 1, 0) + np.roll(O, -1, 0))
            O /= np.maximum(np.linalg.norm(O, axis=1, keepdims=True), 1e-9)
        c = np.abs(P[:, 1]) < 1e-9
        O[c, 1] = 0
        D = -N if direction is None else np.broadcast_to(np.asarray(direction, float), N.shape)
        rings = [(P + O * bevel * .7 - N * bevel * .3, (N + O) / 2**.5),
                 (P + O * bevel - N * bevel, O),
                 (P + O * bevel - N * bevel + D * depth, O)]
        m, prev = len(idx), idx
        for rp, rn in rings:
            v.append(rp)
            n.append(rn / np.maximum(np.linalg.norm(rn, axis=1, keepdims=True), 1e-9))
            cur = np.arange(base, base + m)
            base += m
            nx_ = np.roll(np.arange(m), -1)
            good = ~(skip & skip[nx_])
            q = np.stack([prev[nx_], prev, cur, cur[nx_]], 1)[good]
            f.append(np.hstack([q, -np.ones((len(q), 4), int)]))
            prev = cur
    return Piece(np.vstack(v), np.vstack(n), np.vstack(f)).compact()


def mirror(pc, weld=True):
    """Join a half piece with its mirror image across y = 0."""
    M = np.array([1, -1, 1.0])
    k = len(pc.v)
    on = np.abs(pc.v[:, 1]) < 1e-7
    m = np.arange(k) + k
    if weld:
        m[on] = np.arange(k)[on]
    f2 = np.where(pc.f >= 0, m[pc.f], -1)
    cnt = (pc.f >= 0).sum(1)
    r = -np.ones_like(f2)
    for c in np.unique(cnt):
        s = cnt == c
        r[s, :c] = f2[s, :c][:, ::-1]
    return Piece(np.vstack([pc.v, pc.v * M]), np.vstack([pc.n, pc.n * M]), np.vstack([pc.f, r])).compact()


def flip(pc):
    M = np.array([1, -1, 1.0])
    cnt = (pc.f >= 0).sum(1)
    r = -np.ones_like(pc.f)
    for c in np.unique(cnt):
        s = cnt == c
        r[s, :c] = pc.f[s, :c][:, ::-1]
    return Piece(pc.v * M, pc.n * M, r)
