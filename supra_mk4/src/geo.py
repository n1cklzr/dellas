"""Small geometry kit: lathe, sweep, implicit solids, and Blender object output."""
import math
import numpy as np
import bpy
from mathutils import Matrix, Vector
from panels import Piece


# ------------------------------------------------------------ Blender output
def obj(name, verts, faces, mat, coll, normals=None, smooth=40, parent=None):
    me = bpy.data.meshes.new(name)
    me.from_pydata(np.asarray(verts, float).tolist(), [], [tuple(map(int, f)) for f in faces])
    me.validate(clean_customdata=False)
    me.update()
    me.shade_smooth()
    if normals is not None and len(normals) == len(me.vertices):
        me.normals_split_custom_set_from_vertices(np.asarray(normals, float).tolist())
    elif smooth is not None:
        me.set_sharp_from_angle(angle=math.radians(smooth))
    o = bpy.data.objects.new(name, me)
    coll.objects.link(o)
    if mat is not None:
        me.materials.append(mat)
    if parent is not None:
        o.parent = parent
    return o


def piece_obj(name, pc, mat, coll, **k):
    return obj(name, pc.v, pc.polys(), mat, coll, normals=pc.n, **k)


def link_copy(o, name, coll, matrix=None, parent=None):
    c = bpy.data.objects.new(name, o.data)
    coll.objects.link(c)
    if parent is not None:
        c.parent = parent
    if matrix is not None:
        c.matrix_local = matrix
    return c


# ---------------------------------------------------------------- primitives
def lathe(profile, seg=96, closed=False, arc=None):
    """Revolve (r, y) points about the Y axis. arc=(a0, a1) for part turns."""
    p = np.array(profile, float)
    full = arc is None
    a0, a1 = (0, 2 * np.pi) if full else arc
    t = np.linspace(a0, a1, seg, endpoint=not full)
    v = np.stack([np.outer(np.cos(t), p[:, 0]), np.tile(p[:, 1], (seg, 1)), np.outer(np.sin(t), p[:, 0])], -1)
    m, f = len(p), []
    for i in range(seg if full else seg - 1):
        j = (i + 1) % seg
        for k in range(m if closed else m - 1):
            q = (k + 1) % m
            f.append((i * m + k, j * m + k, j * m + q, i * m + q))
    return v.reshape(-1, 3), f


def resample(pts, n):
    p = np.array(pts, float)
    t = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    s = np.linspace(0, t[-1], n)
    return np.stack([np.interp(s, t, p[:, i]) for i in range(p.shape[1])], -1)


def smooth_path(pts, n=12):
    """Catmull-Rom through 3D points."""
    p = np.array(pts, float)
    q = np.vstack([2 * p[0] - p[1], p, 2 * p[-1] - p[-2]])
    out = []
    for i in range(1, len(q) - 2):
        a, b, c, d = q[i - 1:i + 3]
        for u in np.linspace(0, 1, n, endpoint=False):
            out.append(.5 * (2 * b + (c - a) * u + (2 * a - 5 * b + 4 * c - d) * u**2 + (3 * b - a - 3 * c + d) * u**3))
    return np.array(out + [p[-1]])


def sweep(path, section, up=(0, 0, 1), scale=None, cap=True, closed=False):
    """Sweep a closed 2D section (n,2) along a 3D path. scale: (m,) or (m,2)."""
    P, S = np.asarray(path, float), np.asarray(section, float)
    m, k = len(P), len(S)
    if closed:
        T = np.roll(P, -1, 0) - np.roll(P, 1, 0)
    else:
        T = np.gradient(P, axis=0)
    T /= np.linalg.norm(T, axis=1, keepdims=True)
    U = np.broadcast_to(np.asarray(up, float), T.shape)
    A = np.cross(U, T)
    A /= np.maximum(np.linalg.norm(A, axis=1, keepdims=True), 1e-9)
    B = np.cross(T, A)
    sc = np.ones((m, 2)) if scale is None else np.asarray(scale, float).reshape(m, -1) * np.ones((1, 2))
    v = P[:, None] + A[:, None] * (S[None, :, :1] * sc[:, None, :1]) + B[:, None] * (S[None, :, 1:] * sc[:, None, 1:])
    f = []
    for i in range(m if closed else m - 1):
        j = (i + 1) % m
        for a in range(k):
            b = (a + 1) % k
            f.append((i * k + a, i * k + b, j * k + b, j * k + a))
    if cap and not closed:
        f += [tuple(range(k))[::-1], tuple((m - 1) * k + a for a in range(k))]
    return v.reshape(-1, 3), f


def circle(r, n=16):
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return np.stack([np.cos(t) * r, np.sin(t) * r], -1)


def tube(path, r, n=16, **k):
    return sweep(path, circle(r, n), **k)


def merge(parts):
    V, F, b = [], [], 0
    for v, f in parts:
        V.append(np.asarray(v, float))
        F += [tuple(int(i) + b for i in q) for q in f]
        b += len(v)
    return np.vstack(V), F


def xform(part, M):
    v, f = part
    M = np.array(M)
    v = np.asarray(v, float) @ M[:3, :3].T + M[:3, 3]
    if np.linalg.det(M[:3, :3]) < 0:
        f = [tuple(q)[::-1] for q in f]
    return v, f


def frame(origin, y_axis, up=(0, 0, 1)):
    """Matrix whose local +Y points along y_axis."""
    y = Vector(y_axis).normalized()
    x = y.cross(Vector(up)).normalized()
    z = x.cross(y)
    M = Matrix((x, y, z)).transposed().to_4x4()
    M.translation = Vector(origin)
    return M


def rbox(size, r=.01, seg=4):
    """Rounded box centred on the origin."""
    sx, sy, sz = np.array(size, float) / 2
    r = min(r, sx * .999, sy * .999, sz * .999)
    n = seg
    a = np.linspace(0, np.pi / 2, n + 1)

    def axis(h):
        return np.r_[-h + r - r * np.cos(a), h - r + r * np.sin(a)]

    # map a subdivided cube to a rounded one: clamp to the core, push out by r
    def grid(h):
        return np.r_[np.linspace(-h, -h + r, n + 1), np.linspace(h - r, h, n + 1)]
    gx, gy, gz = grid(sx), grid(sy), grid(sz)
    idx, V, F = {}, [], []

    def vid(p):
        k = tuple(np.round(p, 7))
        if k not in idx:
            idx[k] = len(V)
            V.append(p)
        return idx[k]
    for (g1, g2, ax, h) in ((gy, gz, 0, sx), (gz, gx, 1, sy), (gx, gy, 2, sz)):
        for s in (-1, 1):
            for i in range(len(g1) - 1):
                for j in range(len(g2) - 1):
                    q = []
                    for u, w in ((i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1)):
                        p = [0, 0, 0]
                        p[ax], p[(ax + 1) % 3], p[(ax + 2) % 3] = s * h, g1[u], g2[w]
                        q.append(vid(p))
                    F.append(tuple(q if s > 0 else q[::-1]))
    V = np.array(V, float)
    c = np.clip(V, [-sx + r, -sy + r, -sz + r], [sx - r, sy - r, sz - r])
    d = V - c
    L = np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)
    inf = np.abs(d).max(1, keepdims=True)
    return c + d / L * np.where(inf > 1e-9, r, 0), F


# ----------------------------------------------------------- implicit solids
def sd_box(p, c, h, r=0., R=None):
    q = p - np.asarray(c, float)
    if R is not None:
        q = q @ np.asarray(R)
    q = np.abs(q) - (np.asarray(h, float) - r)
    return np.linalg.norm(np.maximum(q, 0), axis=-1) + np.minimum(q.max(-1), 0) - r


def sd_capsule(p, a, b, r):
    a, b = np.asarray(a, float), np.asarray(b, float)
    pa, ba = p - a, b - a
    t = np.clip((pa @ ba) / (ba @ ba), 0, 1)
    return np.linalg.norm(pa - t[..., None] * ba, axis=-1) - r


def sd_ellipsoid(p, c, r):
    q = p - np.asarray(c, float)
    r = np.asarray(r, float)
    k0 = np.linalg.norm(q / r, axis=-1)
    k1 = np.linalg.norm(q / r**2, axis=-1)
    return k0 * (k0 - 1) / np.maximum(k1, 1e-9)


def rot(axis, deg):
    return np.array(Matrix.Rotation(math.radians(deg), 3, axis))


def sdf_mesh(fn, lo, hi, res):
    """Mesh fn(p) = 0 with marching cubes and exact gradient normals."""
    from skimage.measure import marching_cubes
    lo, hi = np.array(lo, float), np.array(hi, float)
    n = np.ceil((hi - lo) / res).astype(int) + 1
    ax = [lo[i] + np.arange(n[i]) * res for i in range(3)]
    G = np.stack(np.meshgrid(*ax, indexing='ij'), -1)
    d = np.stack([fn(G[i]) for i in range(n[0])], 0)
    v, f, _, _ = marching_cubes(d, 0.0)
    v = v * res + lo
    e = res * .3
    N = np.stack([fn(v + np.eye(3)[i] * e) - fn(v - np.eye(3)[i] * e) for i in range(3)], -1)
    N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-9)
    v = v - N * fn(v)[:, None] * .8
    a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    if (np.cross(b - a, c - a) * N[f[:, 0]]).sum() < 0:
        f = f[:, ::-1]
    return v, f, N
