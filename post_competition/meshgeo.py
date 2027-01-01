"""mesh_geo: 8 geometric channels measured on the reconstructed terrain mesh. POST-COMPETITION research, not part of the entry.

Inputs are the height map and the transmitter position only: no material, no field strength, no random numbers, no labels.
Coordinates are metres: x = col * 256/255, y = (255 - row) * 256/255. The transmitter sits at integer metres (col, 255 - row, z).
"""
import numpy as np
import open3d as o3d
from pydelatin import Delatin
from scipy.interpolate import LinearNDInterpolator
from scipy.spatial import Delaunay

S = 256 / 255
# six sample points inside each receiving triangle (barycentric)
_B = np.array([[1, 1, 1], [4, 1, 1], [1, 4, 1], [1, 1, 4], [2, 2, .5], [.5, 2, 2]], float)
_B /= _B.sum(1)[:, None]


def dmesh(hm):
    """Delatin mesh of the height map (max error 1 cm). Returns vertices P (float64) and upward-facing triangles T (int32)."""
    A = np.ascontiguousarray(np.array(hm, "f4"))
    D = Delatin(A, max_error=0.01)
    v = D.vertices.astype("f8")
    T = D.triangles.reshape(-1, 3).astype("i4")
    c = np.round(v[:, 0]).astype(int)
    r = np.round(v[:, 1]).astype(int)
    if np.abs(A[r, c] - v[:, 2]).max() > 1e-3:      # the library flips the rows
        r = 255 - r
        assert np.abs(A[r, c] - v[:, 2]).max() < 1e-3
    P = np.c_[c * S, (255 - r) * S, A[r, c]]
    n = np.cross(P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]])[:, 2]
    T[n < 0] = T[n < 0][:, ::-1]
    return P, T


def to_grid(C, F):
    """Linear interpolation from triangle centroids C (n, 2) to the 256 x 256 map, row 0 at the top. Returns (channels, 256, 256)."""
    X, Y = np.meshgrid(*[np.linspace(C[:, k].min(), C[:, k].max(), 256) for k in (0, 1)])
    return LinearNDInterpolator(Delaunay(C), F)(X, Y)[::-1].transpose(2, 0, 1)


def mesh_geo(hm, r, c, z, nthreads=1):
    """Channels: lit fraction; facing cosine / 0.3 and / 0.03 (clipped); log10|cos| of the first two terrain crossings;
    sum of log10|cos|; log10 of the mean product; number of crossings. All scaled to roughly [-2, 2]."""
    P, T = dmesh(hm)
    tx = np.array([float(c), 255. - r, float(z)])
    C3 = o3d.core.Tensor
    st = o3d.t.geometry.RaycastingScene(nthreads=nthreads)
    st.add_triangles(C3(P.astype("f4")), C3(T.astype("u4")))
    n = np.cross(P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]])
    n /= np.linalg.norm(n, axis=1)[:, None]

    # straight rays from the transmitter to six points per receiving triangle (terrain + 1 m)
    Q = np.einsum("sk,nkd->nsd", _B, P[T]).reshape(-1, 3) + [0, 0, 1.]
    d = Q - tx
    L = np.linalg.norm(d, axis=1)
    d /= L[:, None]
    I = st.list_intersections(C3(np.c_[np.broadcast_to(tx, d.shape), d].astype("f4")))
    ri = I["ray_ids"].numpy().astype("i8")
    t = I["t_hit"].numpy()
    p = I["primitive_ids"].numpy().astype("i8")
    ok = t < L[ri] - 1e-3
    ri, t, p = ri[ok], t[ok], p[ok]
    o = np.lexsort((t, ri))
    ri, p = ri[o], p[o]
    lc = np.log10(np.clip(abs((d[ri] * n[p]).sum(1)), 1e-3, 1))
    N = len(d)
    cnt = np.bincount(ri, minlength=N)
    s = np.bincount(ri, lc, N)
    k = np.arange(len(ri)) - np.r_[0, np.cumsum(cnt)[:-1]][ri]      # order of each crossing along its ray

    F = np.zeros((N, 6))
    F[:, 0] = cnt == 0
    for m in (0, 1):
        q = k == m
        F[ri[q], 1 + m] = lc[q] / 3
    F[:, 3] = np.maximum(s, -12) / 6
    F[:, 4] = 10. ** s
    F[:, 5] = np.minimum(cnt, 8) / 4
    F = F.reshape(len(T), 6, 6).mean(1)
    F[:, 4] = np.log10(F[:, 4] + 1e-6) / 6

    C = P[T].mean(1)
    u = C + [0, 0, 1] - tx
    u /= np.linalg.norm(u, axis=1)[:, None]
    nd = (n * u).sum(1)
    F = np.c_[F[:, :1], np.clip(nd / .3, -1, 1), np.clip(nd / .03, -1, 1), F[:, 1:]]
    return np.nan_to_num(to_grid(C[:, :2], F)).astype("f4")


_EX = None


def _one(a):
    return mesh_geo(*a)


def batch(hm, r, c, z, workers=4):
    global _EX
    if _EX is None:
        import multiprocessing as mp
        from concurrent.futures import ProcessPoolExecutor
        _EX = ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn"))
    return list(_EX.map(_one, [(h, i, j, float(k)) for h, i, j, k in zip(hm, r, c, z)]))
