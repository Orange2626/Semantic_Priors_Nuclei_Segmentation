"""
TILAnno: Python translation of the MATLAB TILAnno pipeline.

Reference:
    Xiaoxuan Zhang et al., "DDTNet: A dense dual-task network for
    tumor-infiltrating lymphocyte detection and segmentation in
    histopathological images of breast cancer",
    Medical Image Analysis 78, 2022.

Pipeline (tilanno_mask):
    1. seed2contour : initial contour from the seed points
    2. drlse_edge   : edge-based distance-regularised level-set evolution
    3. optimized    : two sparse-field refinements (Chan-Vese, then mean+variance)
"""

import numpy as np
import cv2
from numba import njit
from scipy.ndimage import gaussian_filter, label
from scipy.ndimage import laplace as scipy_laplace
from scipy.spatial import KDTree
from skimage.color import rgb2gray
from skimage.io import imread
from skimage.measure import regionprops
from skimage.morphology import disk, remove_small_objects, binary_dilation


# ---------------------------------------------------------------------------
# Full pipeline
# ---------------------------------------------------------------------------

def load_grey(img_path):
    """Image as a float greyscale array in [0, 255]."""
    return rgb2gray(imread(img_path)).astype(float) * 255.0


def tilanno_mask(Img, points, D, timestep=5.0, iter_inner=5, iter_outer=40,
                 lambda_=5.0, alfa=1.5, epsilon=1.5, mu=None, iter_refine1=100,
                 iter_refine2=150, sigma=1.5, potential='double-well', min_size=10):
    """
    Binary nuclei mask from a greyscale image (see load_grey) and (x, y) seed points.
    D is the expected nucleus diameter used for the initial contour.
    """
    if mu is None:
        mu = 0.2 / timestep
    h, w = Img.shape

    Seed = np.zeros((h, w), dtype=np.uint8)
    for x, y in points:
        if 0 <= y < h and 0 <= x < w:
            Seed[y, x] = 1

    # Edge indicator
    Iy, Ix = np.gradient(gaussian_filter(Img, sigma=sigma))
    g = 1.0 / (1.0 + Ix ** 2 + Iy ** 2)

    # Initial contour, DRLSE, then refinement
    phi0 = seed2contour(Seed, D)
    phi = np.zeros((h, w), dtype=np.float64)
    phi[phi0 > 0] = -2.0
    for _ in range(iter_outer):
        phi = drlse_edge(phi, g, lambda_, mu, alfa, epsilon, timestep, iter_inner, potential)
    phi = optimized(Img, phi0.copy(), phi, iter_refine1, iter_refine2)

    return remove_small_objects(phi > 0, min_size=min_size)


# ---------------------------------------------------------------------------
# Initial contour
# ---------------------------------------------------------------------------

def seed2contour(seed: np.ndarray, D: int) -> np.ndarray:
    """
    Initial contour from a seed raster. Seeds at least D apart from their
    nearest neighbour get a disc of diameter ~D (then a 1 px erosion);
    crowded seeds get a disc of diameter ~D/2. Discs never merge.
    """
    seed = seed.astype(bool)
    labeled, n_blobs = label(seed)
    props = regionprops(labeled)

    initial = np.zeros(seed.shape, dtype=np.float64)
    if n_blobs == 0:
        return initial

    d1 = int(np.floor(D / 2))
    d2 = int(np.floor(D / 4))

    coords = np.array([p.centroid for p in props])
    r = np.clip(np.round(coords[:, 0]).astype(int), 0, seed.shape[0] - 1)
    c = np.clip(np.round(coords[:, 1]).astype(int), 0, seed.shape[1] - 1)

    selem_d1 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * d1 + 1, 2 * d1 + 1))
    selem_d2 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * d2 + 1, 2 * d2 + 1))
    selem_1 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))

    if n_blobs > 1:
        tree = KDTree(np.column_stack((r, c)))
        distances, _ = tree.query(np.column_stack((r, c)), k=2)
        min_distances = distances[:, 1]
    else:
        min_distances = np.array([D])

    isolated = min_distances >= D

    if np.any(isolated):
        canvas = np.zeros(seed.shape, dtype=np.int32)
        canvas[r[isolated], c[isolated]] = np.flatnonzero(isolated) + 1
        dilated = _dilate_labels(canvas, selem_d1)
        dilated = cv2.erode((dilated > 0).astype(np.uint8), selem_1)
        initial[dilated > 0] = 1.0

    if np.any(~isolated):
        canvas = np.zeros(seed.shape, dtype=np.int32)
        canvas[r[~isolated], c[~isolated]] = np.flatnonzero(~isolated) + 1
        dilated = _dilate_labels(canvas, selem_d2)
        initial[dilated > 0] = 1.0

    return initial


def _dilate_labels(label_canvas: np.ndarray, selem: np.ndarray) -> np.ndarray:
    """Dilate each label in turn, writing only into unclaimed pixels, so cells never merge."""
    out = np.zeros_like(label_canvas)
    claimed = np.zeros(label_canvas.shape, dtype=bool)
    for lbl in np.unique(label_canvas):
        if lbl == 0:
            continue
        dilated = cv2.dilate((label_canvas == lbl).astype(np.uint8), selem).astype(bool)
        new_pixels = dilated & ~claimed
        out[new_pixels] = lbl
        claimed |= new_pixels
    return out


# ---------------------------------------------------------------------------
# Level-set helpers
# ---------------------------------------------------------------------------

def mask2phi(mask: np.ndarray):
    """Binary mask to a signed level-set function phi and its zero-level indices C."""
    mask = mask.astype(bool)
    phi = 2.0 * mask.astype(float) - 1.0

    def shift_u(M): return np.roll(M, -1, axis=0)
    def shift_d(M): return np.roll(M, 1, axis=0)
    def shift_l(M): return np.roll(M, -1, axis=1)
    def shift_r(M): return np.roll(M, 1, axis=1)

    is_near = (phi == 1) & (
        (shift_d(phi) == -1) | (shift_u(phi) == -1) |
        (shift_r(phi) == -1) | (shift_l(phi) == -1)
    )
    phi[is_near] = 0.0

    nu, nd = shift_d(phi), shift_u(phi)
    nl, nr = shift_r(phi), shift_l(phi)
    all_pos = (phi == 0) & (nu >= 0) & (nd >= 0) & (nl >= 0) & (nr >= 0)
    all_neg = (phi == 0) & (nu <= 0) & (nd <= 0) & (nl <= 0) & (nr <= 0)
    phi[all_pos] = 1.0
    phi[all_neg] = -1.0

    C = np.flatnonzero(phi == 0)
    return phi, C


@njit(fastmath=True)
def kappa_numba(phi, rr, cc):
    """Mean curvature of phi at pixels (rr, cc), clamping at the image border."""
    H, W = phi.shape
    N = rr.shape[0]
    K = np.empty(N, dtype=np.float64)

    for i in range(N):
        r, c = rr[i], cc[i]
        r_sub = r - 1 if r > 0 else 0
        r_add = r + 1 if r < H - 1 else H - 1
        c_sub = c - 1 if c > 0 else 0
        c_add = c + 1 if c < W - 1 else W - 1

        mp = phi[r, c]
        sD = phi[r_sub, c]
        sU = phi[r_add, c]
        sR = phi[r, c_sub]
        sL = phi[r, c_add]
        sUL = phi[r_sub, c_sub]
        sUR = phi[r_sub, c_add]
        sDL = phi[r_add, c_sub]
        sDR = phi[r_add, c_add]

        dx = (sL - sR) / 2.0
        dy = (sU - sD) / 2.0
        dxx = sL - 2.0 * mp + sR
        dyy = sU - 2.0 * mp + sD
        dxy = (sUL + sDR - sUR - sDL) / 4.0

        dx2 = dx * dx
        dy2 = dy * dy
        K[i] = (dx2 * dyy + dy2 * dxx - 2.0 * dx * dy * dxy) / (dx2 + dy2 + 1e-10)

    return K


# ---------------------------------------------------------------------------
# Speed functionals for the sparse-field refinement
# ---------------------------------------------------------------------------

class MeanSpeed:
    """Chan-Vese speed functional."""

    def init(self, img: np.ndarray, phi: np.ndarray, C: np.ndarray):
        self.img = img.astype(float)
        inside = np.flatnonzero(phi >= 0)
        outside = np.flatnonzero(phi < 0)
        self.in_area = inside.size
        self.in_mean = self.img.flat[inside].mean() if inside.size else 0.0
        self.out_area = outside.size
        self.out_mean = self.img.flat[outside].mean() if outside.size else 0.0

    def init_iteration(self, phi: np.ndarray, C: np.ndarray) -> np.ndarray:
        if C.size == 0:
            return np.empty(0)
        u, v = self.in_mean, self.out_mean
        I = self.img.flat[C]
        F = (I - u) ** 2 - (I - v) ** 2
        mx = np.max(np.abs(F))
        if mx > 0:
            F /= mx
        rr, cc = np.unravel_index(C, phi.shape)
        F -= 0.8 * kappa_numba(phi, rr, cc)
        return F

    def move_in(self, p):
        if p.size == 0:
            return
        vals = self.img.flat[p]
        I1, n = vals.sum(), vals.size
        self.in_mean = (self.in_mean * self.in_area + I1) / max(self.in_area + n, 1)
        self.in_area += n
        self.out_mean = (self.out_mean * self.out_area - I1) / max(self.out_area - n, 1)
        self.out_area -= n

    def move_out(self, p):
        if p.size == 0:
            return
        vals = self.img.flat[p]
        I1, n = vals.sum(), vals.size
        self.out_mean = (self.out_mean * self.out_area + I1) / max(self.out_area + n, 1)
        self.out_area += n
        self.in_mean = (self.in_mean * self.in_area - I1) / max(self.in_area - n, 1)
        self.in_area -= n


class MeanVarSpeed:
    """Rousson-Deriche mean + variance speed functional."""

    def init(self, img: np.ndarray, phi: np.ndarray, C: np.ndarray):
        self.img = img.astype(float)
        inside, outside = np.flatnonzero(phi >= 0), np.flatnonzero(phi < 0)
        self.in_area = inside.size
        self.in_mean = self.img.flat[inside].mean() if inside.size else 0.0
        self.in_var = self.img.flat[inside].var(ddof=0) if inside.size else 0.0
        self.out_area = outside.size
        self.out_mean = self.img.flat[outside].mean() if outside.size else 0.0
        self.out_var = self.img.flat[outside].var(ddof=0) if outside.size else 0.0

    def init_iteration(self, phi: np.ndarray, C: np.ndarray) -> np.ndarray:
        if C.size == 0:
            return np.empty(0)
        eps_val = np.finfo(float).eps
        u, uu = self.in_mean, self.in_var + eps_val
        v, vv = self.out_mean, self.out_var + eps_val
        I = self.img.flat[C]
        F = np.log(uu / vv) + ((I - u) ** 2) / uu - ((I - v) ** 2) / vv
        mx = np.max(np.abs(F))
        if mx > 0:
            F /= mx
        rr, cc = np.unravel_index(C, phi.shape)
        F -= 0.1 * kappa_numba(phi, rr, cc)
        return F

    def move_in(self, p):
        if p.size == 0:
            return
        vals = self.img.flat[p]
        n, I1, I2 = vals.size, vals.sum(), np.sum(vals ** 2)

        den_f = max(self.out_area - n, 1)
        Exx_f = ((self.out_var + self.out_mean ** 2) * self.out_area - I2) / den_f
        self.out_mean = (self.out_mean * self.out_area - I1) / den_f
        self.out_var = max(Exx_f - self.out_mean ** 2, 0.0)
        self.out_area -= n

        den_t = max(self.in_area + n, 1)
        Exx_t = ((self.in_var + self.in_mean ** 2) * self.in_area + I2) / den_t
        self.in_mean = (self.in_mean * self.in_area + I1) / den_t
        self.in_var = max(Exx_t - self.in_mean ** 2, 0.0)
        self.in_area += n

    def move_out(self, p):
        if p.size == 0:
            return
        vals = self.img.flat[p]
        n, I1, I2 = vals.size, vals.sum(), np.sum(vals ** 2)

        den_f = max(self.in_area - n, 1)
        Exx_f = ((self.in_var + self.in_mean ** 2) * self.in_area - I2) / den_f
        self.in_mean = (self.in_mean * self.in_area - I1) / den_f
        self.in_var = max(Exx_f - self.in_mean ** 2, 0.0)
        self.in_area -= n

        den_t = max(self.out_area + n, 1)
        Exx_t = ((self.out_var + self.out_mean ** 2) * self.out_area + I2) / den_t
        self.out_mean = (self.out_mean * self.out_area + I1) / den_t
        self.out_var = max(Exx_t - self.out_mean ** 2, 0.0)
        self.out_area += n


# ---------------------------------------------------------------------------
# Sparse-field level set (Whitaker), vectorised
# ---------------------------------------------------------------------------

def safe_peek_neighbors(phi: np.ndarray, rr: np.ndarray, cc: np.ndarray) -> np.ndarray:
    """phi at the 4-neighbours of (rr, cc), clamped at the border; shape (4, N)."""
    H, W = phi.shape
    r_d, r_u = np.clip(rr - 1, 0, H - 1), np.clip(rr + 1, 0, H - 1)
    c_r, c_l = np.clip(cc - 1, 0, W - 1), np.clip(cc + 1, 0, W - 1)
    return np.vstack([phi[rr, c_r], phi[rr, c_l], phi[r_u, cc], phi[r_d, cc]])


def ls_sparse(phi: np.ndarray, L_z: np.ndarray, h, iter_count: int):
    """Sparse-field evolution of phi from zero level L_z with speed functional h."""
    CFL = 0.15

    def shift_D(M): return np.vstack([M[0:1, :], M[:-1, :]])
    def shift_U(M): return np.vstack([M[1:, :], M[-1:, :]])
    def shift_R(M): return np.hstack([M[:, 0:1], M[:, :-1]])
    def shift_L(M): return np.hstack([M[:, 1:], M[:, -1:]])

    Nd, Nu, Nr, Nl = shift_D(phi), shift_U(phi), shift_R(phi), shift_L(phi)
    cond_i = (phi < -0.5) & ((Nu >= -0.5) | (Nd >= -0.5) | (Nl >= -0.5) | (Nr >= -0.5))
    cond_o = (phi > 0.5) & ((Nu <= 0.5) | (Nd <= 0.5) | (Nl <= 0.5) | (Nr <= 0.5))
    L_i = np.flatnonzero(cond_i)
    L_o = np.flatnonzero(cond_o)

    L_rev = np.full(phi.shape, 2, dtype=np.int8)
    L_rev[phi < 0] = -2
    L_rev.flat[L_i] = -1
    L_rev.flat[L_o] = 1
    L_rev.flat[L_z] = 0

    for _ in range(iter_count):
        if L_z.size == 0:
            break

        L_z_old = L_z.copy()
        L_z_phi_old = phi.flat[L_z].copy()

        F = h.init_iteration(phi, L_z)
        if F.size > 0:
            max_f = np.max(np.abs(F))
            if max_f > 0:
                phi.flat[L_z] -= CFL * F / max_f

        phi_z = phi.flat[L_z]
        S_i = L_z[phi_z < -0.5]
        S_o = L_z[phi_z > 0.5]
        L_z = L_z[(phi_z >= -0.5) & (phi_z <= 0.5)]

        if L_i.size > 0:
            rr_i, cc_i = np.unravel_index(L_i, phi.shape)
            phi.flat[L_i] = np.max(safe_peek_neighbors(phi, rr_i, cc_i), axis=0) - 1.0
        if L_o.size > 0:
            rr_o, cc_o = np.unravel_index(L_o, phi.shape)
            phi.flat[L_o] = np.min(safe_peek_neighbors(phi, rr_o, cc_o), axis=0) + 1.0

        phi_i = phi.flat[L_i]
        S_zi = L_i[phi_i >= -0.5]
        L_rev.flat[L_i[phi_i < -1.5]] = -2
        L_i = L_i[(phi_i >= -1.5) & (phi_i < -0.5)]

        phi_o = phi.flat[L_o]
        S_zo = L_o[phi_o <= 0.5]
        L_rev.flat[L_o[phi_o > 1.5]] = 2
        L_o = L_o[(phi_o > 0.5) & (phi_o <= 1.5)]

        L_rev.flat[S_i] = -1
        L_rev.flat[S_o] = 1
        if S_zi.size > 0:
            L_rev.flat[S_zi] = 0
        if S_zo.size > 0:
            L_rev.flat[S_zo] = 0

        is_near = ((shift_L(L_rev) == 0) | (shift_R(L_rev) == 0) |
                   (shift_U(L_rev) == 0) | (shift_D(L_rev) == 0))
        S_oo = np.flatnonzero((L_rev == 2) & is_near)
        S_ii = np.flatnonzero((L_rev == -2) & is_near)

        L_o = np.concatenate([L_o, S_o, S_oo])
        L_i = np.concatenate([L_i, S_i, S_ii])
        L_z = np.concatenate([L_z, S_zi, S_zo])

        L_rev.flat[S_ii] = -1
        L_rev.flat[S_oo] = 1

        if S_ii.size > 0:
            rr_ii, cc_ii = np.unravel_index(S_ii, phi.shape)
            phi.flat[S_ii] = np.max(safe_peek_neighbors(phi, rr_ii, cc_ii), axis=0) - 1.0
        if S_oo.size > 0:
            rr_oo, cc_oo = np.unravel_index(S_oo, phi.shape)
            phi.flat[S_oo] = np.min(safe_peek_neighbors(phi, rr_oo, cc_oo), axis=0) + 1.0

        L_z_phi_new = phi.flat[L_z_old]
        idx_out = L_z_old[(L_z_phi_old >= 0) & (L_z_phi_new < 0)]
        idx_in = L_z_old[(L_z_phi_old < 0) & (L_z_phi_new >= 0)]
        h.move_in(idx_in)
        h.move_out(idx_out)

    return phi, L_z


def refine(img: np.ndarray, mask: np.ndarray, iterations: int, speed_functional: str = 'mean') -> np.ndarray:
    """Sparse-field refinement of a binary mask; speed_functional is 'mean' or 'mean_var'."""
    mask = binary_dilation(mask.astype(bool), disk(1))
    speed_map = {'mean': MeanSpeed, 'mean_var': MeanVarSpeed}
    h = speed_map.get(speed_functional, MeanSpeed)()

    phi, C = mask2phi(mask)
    if len(C) == 0:
        print("  [Warning] Skipping sparse refinement: empty zero level.")
        return phi

    h.init(img, phi, C)
    phi, _ = ls_sparse(phi, C, h, iterations)
    return phi


def optimized(Img: np.ndarray, phi0: np.ndarray, phi: np.ndarray, iter_refine1: int, iter_refine2: int) -> np.ndarray:
    """Two-stage refinement after DRLSE: Chan-Vese on a dilated mask, then mean+variance on an eroded one."""
    binary = np.zeros(phi.shape, dtype=np.uint8)
    binary[phi < 0] = 1
    binary = cv2.dilate(binary, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    binary[phi0 == 1] = 1
    phi = refine(Img, binary, iter_refine1, 'mean')

    binary2 = np.zeros(phi.shape, dtype=np.uint8)
    binary2[phi > 0] = 1
    binary2 = cv2.erode(binary2, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    binary2[phi0 == 1] = 1
    phi = refine(Img, binary2, iter_refine2, 'mean_var')

    return phi


# ---------------------------------------------------------------------------
# DRLSE (distance-regularised level-set evolution, edge-based)
# ---------------------------------------------------------------------------

def _neumann_bc(phi: np.ndarray) -> np.ndarray:
    """Zero-flux boundary conditions, as MATLAB's NeumannBoundCond."""
    g = phi.copy()
    g[np.ix_([0, -1], [0, -1])] = g[np.ix_([2, -3], [2, -3])]
    g[[0, -1], 1:-1] = g[[2, -3], 1:-1]
    g[1:-1, [0, -1]] = g[1:-1, [2, -3]]
    return g


def _dirac(x: np.ndarray, sigma: float) -> np.ndarray:
    """Regularised Dirac delta."""
    d = np.zeros_like(x)
    mask = np.abs(x) <= sigma
    d[mask] = (1.0 + np.cos(np.pi * x[mask] / sigma)) / (2.0 * sigma)
    return d


def _div(nx: np.ndarray, ny: np.ndarray) -> np.ndarray:
    """Divergence, with MATLAB's axis orientation."""
    _, nxx = np.gradient(nx)
    nyy, _ = np.gradient(ny)
    return nxx + nyy


def _dist_reg_p2(phi, phi_x, phi_y):
    """Double-well distance regularisation term."""
    eps = 1e-10
    s = np.sqrt(phi_x ** 2 + phi_y ** 2)
    ps = np.where(s <= 1.0, np.sin(2.0 * np.pi * s) / (2.0 * np.pi), s - 1.0)
    dps = ps / (s + eps)
    flux_x = dps * phi_x - phi_x
    flux_y = dps * phi_y - phi_y
    return np.gradient(flux_x, axis=1) + np.gradient(flux_y, axis=0) + scipy_laplace(phi)


def drlse_edge(phi: np.ndarray, g: np.ndarray, lam: float, mu: float, alfa: float,
               epsilon: float, timestep: float, iterations: int,
               potential_function: str = 'double-well') -> np.ndarray:
    """Edge-based DRLSE; potential_function is 'double-well' or 'single-well'."""
    phi = phi.copy()
    vy, vx = np.gradient(g)

    for _ in range(iterations):
        phi = _neumann_bc(phi)
        phi_y, phi_x = np.gradient(phi)
        s = np.sqrt(phi_x ** 2 + phi_y ** 2)
        Nx = phi_x / (s + 1e-10)
        Ny = phi_y / (s + 1e-10)
        curvature = _div(Nx, Ny)

        if potential_function == 'single-well':
            dist_reg = scipy_laplace(phi) - curvature
        else:
            dist_reg = _dist_reg_p2(phi, phi_x, phi_y)

        dirac_phi = _dirac(phi, epsilon)
        area_term = dirac_phi * g
        edge_term = dirac_phi * (vx * Nx + vy * Ny) + dirac_phi * g * curvature
        phi += timestep * (mu * dist_reg + lam * edge_term + alfa * area_term)

    return phi
