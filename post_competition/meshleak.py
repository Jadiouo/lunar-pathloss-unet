"""mesh_leak: 4 channels counting straight rays per receiving triangle. POST-COMPETITION research, not part of the entry.

After every hit, Mitsuba moves the ray origin along the surface normal by (1 + max|p|) * RayEpsilon, about 1 cm on these maps.
The receiving surface is a copy of the terrain 1 m up in the same scene, so at grazing angles the shifted ray can miss the next
triangle. This file follows straight rays from the transmitter with that shift and counts what reaches each receiving triangle.
It has no reflection, no material, no field strength and reads no labels. But it copies a numerical artefact of the simulator,
which is why it very likely falls under rule 2.6.d and could not have been used in the competition.
"""
import ctypes as ct
import os

import numpy as np
import open3d as o3d

try:
    from .meshgeo import dmesh, to_grid
except ImportError:
    from meshgeo import dmesh, to_grid

EPS = float(np.float32(1500 * 2.0 ** -24))      # mitsuba math::RayEpsilon<float>
ORIGIN = (-128., -128., 0.)                     # map centre at x = y = 0; the shift depends on |p|, so the origin matters
C3 = o3d.core.Tensor


def bary(K):
    """K well-spread barycentric points."""
    k = (np.arange(K) + .5) / K
    u = np.sqrt(k)
    v = (np.arange(K) * 0.6180339887498949 + .5) % 1
    return np.c_[1 - u, u * (1 - v), u * v]


def _lib():
    fn = os.path.join(os.path.dirname(os.path.abspath(__file__)), "leakstep.so")
    if not os.path.exists(fn):
        raise FileNotFoundError("build it first: gcc -O2 -ffp-contract=off -shared -fPIC leakstep.c -o leakstep.so -lm")
    L = ct.CDLL(fn)
    p = ct.c_void_p
    L.step.restype = L.rhostep.restype = ct.c_long
    L.step.argtypes = [ct.c_long] + [p] * 11 + [ct.c_long, p, ct.c_float, ct.c_int]
    L.rhostep.argtypes = [ct.c_long] + [p] * 6
    return L


def _ptr(x):
    return x.ctypes.data


def _scene(V, F, nth):
    s = o3d.t.geometry.RaycastingScene(nthreads=nth)
    s.add_triangles(C3(V.astype("f4")), C3(F.astype("u4")))
    return s


def trace(P, T, tx, off=ORIGIN, K=64, eps=EPS, maxit=60, nth=4):
    """Per triangle: count of rays that never crossed terrain, count of all rays, count * prod|cos|, mean sum of log10|cos|.
    Counts are relative to the unobstructed case. eps=0 switches the origin shift off."""
    L = _lib()
    off = np.array(off)
    P = (P + off).astype("f4")
    tx = (np.asarray(tx) + off).astype("f4")
    n0 = len(T)
    up = np.float32([0, 0, 1])
    V = np.r_[P, P + up]                # terrain, then the receiving surface
    F = np.r_[T, T + len(P)]
    N = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    N /= np.linalg.norm(N, axis=1)[:, None]
    N = N.astype("f4")

    # K rays aimed at every receiving triangle, sorted by direction for speed
    Q = np.einsum("sk,nkd->nsd", bary(K).astype("f4"), V[F[n0:]]).reshape(-1, 3)
    tgt = np.repeat(np.arange(n0), K)
    D = Q - tx
    D /= np.linalg.norm(D, axis=1)[:, None]
    D = D.astype("f4")
    od = np.lexsort((D[:, 2], np.floor(np.arctan2(D[:, 1], D[:, 0]) * 160).astype("i4")))
    D, tgt = D[od], tgt[od]
    start = np.c_[np.broadcast_to(tx, D.shape), D].astype("f4")

    # Solid angle of each receiving triangle, and the sampling density of each ray: the sum of K / solid angle over
    # every receiving triangle along its (unshifted) direction. Each ray is weighted by 1 / density.
    A = .5 * np.linalg.norm(np.cross(V[F[n0:, 1]] - V[F[n0:, 0]], V[F[n0:, 2]] - V[F[n0:, 0]]).astype("f8"), axis=1)
    ce = V[F[n0:]].mean(1) - tx
    r2 = (ce ** 2).sum(1)
    Om = np.maximum(A * abs((N[n0:] * ce).sum(1)) / np.sqrt(r2), 1e-7) / r2
    sm = _scene(P + up, T, nth)
    ray, m = start.copy(), len(D)
    a = np.arange(m, dtype="i8")
    rho = np.zeros(m)
    iw = (K / Om).astype("f8")
    for _ in range(80):
        h = sm.cast_rays(C3.from_numpy(ray[:m]), nthreads=nth)
        t, p = h["t_hit"].numpy(), h["primitive_ids"].numpy()
        m = L.rhostep(m, _ptr(t), _ptr(p), _ptr(a), _ptr(ray), _ptr(iw), _ptr(rho))
        if not m:
            break
    W = (1 / np.maximum(rho, K / Om[tgt])).astype("f8")

    # follow the rays through terrain and receiving surface, shifting the origin after every hit
    st = _scene(V, F, nth)
    ray, m = start.copy(), len(D)
    a = np.arange(m, dtype="i8")
    s = np.zeros(m, "f4")
    c = np.zeros(m, "i2")
    R = np.zeros((n0, 4))
    F4, N4, V4 = np.ascontiguousarray(F, "i4"), np.ascontiguousarray(N, "f4"), np.ascontiguousarray(V, "f4")
    for _ in range(maxit):
        h = st.cast_rays(C3.from_numpy(ray[:m]), nthreads=nth)
        t, p = h["t_hit"].numpy(), h["primitive_ids"].numpy()
        uv = np.ascontiguousarray(h["primitive_uvs"].numpy())
        m = L.step(m, _ptr(t), _ptr(p), _ptr(uv), _ptr(a), _ptr(ray), _ptr(s), _ptr(c), _ptr(W),
                   _ptr(V4), _ptr(F4), _ptr(N4), n0, _ptr(R), eps, 12)
        if not m:
            break
    R[:, 3] /= np.maximum(R[:, 1], 1e-30)
    R[:, :3] /= Om[:, None]
    return R


def mesh_leak(hm, r, c, z, K=32, nth=1):
    """The four columns of trace() as log-scaled 256 x 256 channels, roughly in [-1, 0.2]."""
    P, T = dmesh(hm)
    R = trace(P, T, np.array([float(c), 255. - r, float(z)]), K=K, nth=nth)
    lg = lambda x, floor: np.log10(np.maximum(x, floor))
    F = np.c_[lg(R[:, 0], 1e-3) / 3, lg(R[:, 1], 1e-3) / 3, lg(R[:, 2], 1e-6) / 6, np.maximum(R[:, 3], -10) / 10]
    F = np.minimum(F, [.2, .2, .1, 0.])
    return np.nan_to_num(to_grid(P[T].mean(1)[:, :2], F)).astype("f4")


_EX = None


def _one(a):
    return mesh_leak(*a)


def batch(hm, r, c, z, workers=4):
    global _EX
    if _EX is None:
        import multiprocessing as mp
        from concurrent.futures import ProcessPoolExecutor
        _EX = ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn"))
    return list(_EX.map(_one, [(h, i, j, float(k)) for h, i, j, k in zip(hm, r, c, z)]))
