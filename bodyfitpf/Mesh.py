"""Q1/Q2 body-fitted mesh construction, mapping and geometric checks.

Author: Tao Chen
Email: chentaosx@hotmail.com
"""

import itertools
from functools import lru_cache
import numpy as np
from numpy.polynomial.legendre import leggauss
from bodyfitpf.Integration import Q1Quadrature

SIGNS = np.array(
    [
        [-1, -1, -1],
        [1, -1, -1],
        [1, 1, -1],
        [-1, 1, -1],
        [-1, -1, 1],
        [1, -1, 1],
        [1, 1, 1],
        [-1, 1, 1],
    ],
    float,
)


FACES = np.array(
    [[0, 3, 2, 1], [4, 5, 6, 7], [0, 1, 5, 4], [1, 2, 6, 5], [2, 3, 7, 6], [3, 0, 4, 7]]
)


def Q1Basis(points):
    """Evaluate eight-node Q1 basis values and derivatives in the SIGNS node order."""
    p = np.atleast_2d(points)
    t = (1 + p[:, None, :] * SIGNS) / 2
    b = np.prod(t, axis=-1)
    d = np.stack(
        [
            np.prod(np.delete(t, k, axis=-1), axis=-1) * SIGNS[:, k] / 2
            for k in range(3)
        ],
        axis=-1,
    )
    return b, d


def CellsFromNodes(nodes):
    """Extract Q1 cells from a structured (nz, ny, nx, 3) physical node array."""
    return np.stack(
        [
            nodes[:-1, :-1, :-1],
            nodes[:-1, :-1, 1:],
            nodes[:-1, 1:, 1:],
            nodes[:-1, 1:, :-1],
            nodes[1:, :-1, :-1],
            nodes[1:, :-1, 1:],
            nodes[1:, 1:, 1:],
            nodes[1:, 1:, :-1],
        ],
        axis=-2,
    ).reshape(-1, 8, 3)


def CheckQ1Mesh(cells):
    """Check sampled Q1 Jacobians and return volume and scaled-Jacobian diagnostics."""
    c = np.asarray(cells, float)
    if c.ndim != 3 or c.shape[1:] != (8, 3) or not np.all(np.isfinite(c)):
        raise ValueError("Expected finite (ncell,8,3) hexahedral vertices")
    p = np.array(list(itertools.product(np.linspace(-1, 1, 5), repeat=3)))
    _, d = Q1Basis(p)
    j = np.einsum("qvk,cvd->cqdk", d, c)
    det = np.linalg.det(j)
    scaled = det / np.prod(np.linalg.norm(j, axis=-2), axis=-1)
    if np.any(det <= 0) or not np.all(np.isfinite(scaled)):
        raise ValueError("Nonpositive or degenerate sampled Q1 Jacobian")
    _, w = Q1Quadrature(c, 3)
    return dict(
        cells=len(c),
        min_sampled_jacobian_m3=float(det.min()),
        min_sampled_scaled_jacobian=float(scaled.min()),
        volume_m3=float(w.sum()),
        validity_check="5x5x5 samples per cell; not a global injectivity proof",
    )


def CheckQ1Exterior(obs, cells):
    """Reject stations inside/on source cells by inverse Q1 mapping.

    The public all-component forward API is exterior-only. Source-free boreholes
    are allowed if the model explicitly leaves a void. Cell interiors need the
    contact terms of the second derivative and are not silently approximated.
    """
    lo, hi = cells.min(axis=1), cells.max(axis=1)
    eps = max(float(np.ptp(cells, axis=(0, 1)).max()) * 1e-10, 1e-10)
    for p in obs:
        candidates = np.where(
            np.all(p >= lo - eps, axis=1) & np.all(p <= hi + eps, axis=1)
        )[0]
        for k in candidates:
            xi = np.zeros(3)
            for _ in range(30):
                b, d = Q1Basis(xi)
                residual = b[0] @ cells[k] - p
                if np.linalg.norm(residual) < eps:
                    break
                jac = cells[k].T @ d[0]
                try:
                    xi -= np.linalg.solve(jac, residual)
                except np.linalg.LinAlgError:
                    raise ValueError(
                        "Cannot classify station relative to cell"
                    ) from None
                if np.linalg.norm(xi) > 100:
                    break
            b, _ = Q1Basis(xi)
            if (
                np.linalg.norm(b[0] @ cells[k] - p) < eps
                and np.max(abs(xi)) <= 1 + 1e-9
            ):
                raise ValueError(
                    "Receiver is inside/on an active cell; exterior API only"
                )
            if np.linalg.norm(b[0] @ cells[k] - p) >= eps:
                raise ValueError("Inverse-map station classification did not converge")


def SplitHex(cell):
    """Exact restriction of a trilinear map to its eight reference subcubes."""
    centres = SIGNS * 0.5
    b, _ = Q1Basis((centres[:, None, :] + SIGNS[None] * 0.5).reshape(-1, 3))
    return (b @ cell).reshape(8, 8, 3)


def Q1SurfaceQuadrature(cells, order=8):
    """Coordinates and outward vector-area weights on all six bilinear faces."""
    p, w = leggauss(order)
    ii = np.array(list(itertools.product(range(order), repeat=2)))
    uv = p[ii]
    signs = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]])
    t = (1 + uv[:, None, :] * signs) / 2
    b = np.prod(t, axis=-1)
    du = signs[None, :, 0] / 2 * t[:, :, 1]
    dv = signs[None, :, 1] / 2 * t[:, :, 0]
    faces = np.asarray(cells)[:, FACES]
    q = np.einsum("qv,cfvd->cfqd", b, faces)
    area = np.cross(
        np.einsum("qv,cfvd->cfqd", du, faces), np.einsum("qv,cfvd->cfqd", dv, faces)
    )
    area *= np.prod(w[ii], axis=-1)[None, None, :, None]
    return q.reshape(len(cells), -1, 3), area.reshape(len(cells), -1, 3)


def TerrainMesh(numOfIntervals=10):
    """Terrain plus folded layers and a laterally bounded, warped buried lens.

    Three conforming vertical blocks. Region ids: 0 overburden, 1 host,
    2 dense/magnetic lens, 3 basement. All interfaces are shared mesh faces.
    """
    if numOfIntervals < 4:
        raise ValueError("At least four lateral intervals required")
    k = numOfIntervals // 4

    def BuildAxis(a, b):
        return np.r_[
            np.linspace(-400, a, k + 1)[:-1],
            np.linspace(a, b, numOfIntervals - 2 * k + 1)[:-1],
            np.linspace(b, 400, k + 1),
        ]

    x = BuildAxis(-200, 200)
    y = BuildAxis(-160, 160)
    yy, xx = np.meshgrid(y, x, indexing="ij")

    def TerrainSurface(x, y):
        return -65 * np.exp(-((x + 80) ** 2 + (y - 40) ** 2) / 190**2) + 18 * np.sin(
            x / 150
        ) * np.cos(y / 170)

    top = TerrainSurface(xx, yy)
    upper = 100 + 32 * np.sin(xx / 180) * np.cos(yy / 210) + 0.05 * xx
    lower = upper + 55 + 15 * np.cos(xx / 160 + yy / 190)
    horizons = [top, upper, lower, np.full_like(top, 420.0)]
    counts = [3, 2, 3]
    layers = []
    blocks = []
    for ib, (a, b, k) in enumerate(zip(horizons[:-1], horizons[1:], counts)):
        for j in range(k):
            layers.append(a + (b - a) * j / k)
            blocks.append(ib)
    layers.append(horizons[-1])
    zz = np.array(layers)
    xx = np.broadcast_to(xx, zz.shape).copy()
    yy = np.broadcast_to(yy, zz.shape).copy()
    depth = (zz - np.broadcast_to(top, zz.shape)) / (420 - top)
    shift = (
        np.sin(np.pi * depth)
        * np.sin(np.pi * (xx + 400) / 800)
        * np.sin(np.pi * (yy + 400) / 800)
    )
    xx += 35 * shift * np.cos(yy / 200)
    yy += 22 * shift * np.sin(xx / 230)
    nodes = np.stack([xx, yy, zz], axis=-1)
    cellBlock = np.broadcast_to(
        np.array(blocks)[:, None, None], (8, numOfIntervals, numOfIntervals)
    )
    u = (x[:-1] + x[1:]) / 2
    v = (y[:-1] + y[1:]) / 2
    vv, uu = np.meshgrid(v, u, indexing="ij")
    footprint = (abs(uu) < 200) & (abs(vv) < 160)
    region = np.where(cellBlock == 0, 0, np.where(cellBlock == 2, 3, 1))
    region[(cellBlock == 1) & np.broadcast_to(footprint, region.shape)] = 2
    return nodes, CellsFromNodes(nodes), region.ravel(), TerrainSurface


Q2_POINTS = np.array(list(itertools.product((-1.0, 0.0, 1.0), repeat=3)))


def GeometryDegree(cells):
    """Validate finite geometry shape and return degree 1 for 8 nodes or 2 for 27 nodes."""
    c = np.asarray(cells, float)
    if (
        c.ndim != 3
        or c.shape[-1] != 3
        or c.shape[1] not in (8, 27)
        or not np.all(np.isfinite(c))
    ):
        raise ValueError("Finite (ncell,8,3) or (ncell,27,3) geometry required")
    return 1 if c.shape[1] == 8 else 2


def MappedBasis(points, degree):
    """Evaluate Q1/Q2 tensor-product shape functions and reference derivatives.

    points has shape (npoint, 3); the reference domain is [-1, 1]^3.
    Returns basis (npoint, nnode) and derivatives (npoint, nnode, 3).
    Q1 follows SIGNS; Q2 follows Q2_POINTS, with its last index varying fastest.
    """
    if degree == 1:
        return Q1Basis(points)
    if degree != 2:
        raise ValueError("Only Q1 or Q2 supported")
    x = np.atleast_2d(points)
    b1 = np.stack([x * (x - 1) / 2, 1 - x * x, x * (x + 1) / 2], axis=-1)
    d1 = np.stack([x - 0.5, -2 * x, x + 0.5], axis=-1)
    idx = (Q2_POINTS + 1).astype(int)
    terms = np.stack([b1[:, i, idx[:, i]] for i in range(3)], axis=-1)
    b = np.prod(terms, axis=-1)
    d = np.stack(
        [
            d1[:, i, idx[:, i]] * np.prod(np.delete(terms, i, axis=-1), axis=-1)
            for i in range(3)
        ],
        axis=-1,
    )
    return b, d


@lru_cache(maxsize=32)
def VolumeRule(degree, order):
    """Cache reference basis values, derivatives and tensor-product Gaussian weights."""
    if not isinstance(order, (int, np.integer)) or order < 1:
        raise ValueError("Positive integer order required")
    p, w = leggauss(order)
    ii = np.array(list(itertools.product(range(order), repeat=3)))
    b, d = MappedBasis(p[ii], degree)
    return b, d, np.prod(w[ii], axis=1)


def MappedQuadrature(cells, degree, order):
    """Return physical source points (m) and volume weights (m^3).

    cells is (ncell, nnode, 3); degree is 1 or 2 and order is the
    number of Gaussian points per axis. Outputs have shapes
    (ncell, order^3, 3) and (ncell, order^3). Nonpositive sampled
    integration Jacobians are rejected; global mesh validity is not proved.
    """
    b, d, w = VolumeRule(degree, order)
    q = np.einsum("qv,cvd->cqd", b, cells)
    jac = np.einsum("qvk,cvd->cqdk", d, cells)
    det = np.linalg.det(jac)
    if np.any(det <= 0):
        raise ValueError("Nonpositive integration Jacobian")
    return q, det * w[None]


@lru_cache(maxsize=24)
def SurfaceRule(degree, order):
    """Cache oriented face basis values; Q2 faces use their nine active nodes."""
    p, w = leggauss(order)
    ii = np.array(list(itertools.product(range(order), repeat=2)))
    uv = p[ii]
    if degree == 1:
        signs = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]])
        t = (1 + uv[:, None, :] * signs) / 2
        return (
            np.prod(t, axis=-1),
            signs[None, :, 0] / 2 * t[:, :, 1],
            signs[None, :, 1] / 2 * t[:, :, 0],
            np.prod(w[ii], axis=1),
            FACES,
            np.ones(6),
        )
    # Only the nine nodes on a Q2 face affect its coordinates and tangents.
    idx = np.array(list(itertools.product(range(3), repeat=2)))
    v = np.stack([uv * (uv - 1) / 2, 1 - uv * uv, uv * (uv + 1) / 2], axis=-1)
    d = np.stack([uv - 0.5, -2 * uv, uv + 0.5], axis=-1)
    b = v[:, 0, idx[:, 0]] * v[:, 1, idx[:, 1]]
    du = d[:, 0, idx[:, 0]] * v[:, 1, idx[:, 1]]
    dv = v[:, 0, idx[:, 0]] * d[:, 1, idx[:, 1]]
    faces = []
    orient = []
    for k in range(3):
        a, bb = (k + 1) % 3, (k + 2) % 3
        for sign in (-1, 1):
            nodes = np.zeros((9, 3))
            nodes[:, k] = sign
            nodes[:, a] = idx[:, 0] - 1
            nodes[:, bb] = idx[:, 1] - 1
            faces.append(
                [np.where(np.all(Q2_POINTS == node, axis=1))[0][0] for node in nodes]
            )
            orient.append(sign)
    return b, du, dv, np.prod(w[ii], axis=1), np.array(faces), np.array(orient)


def MappedSurfaceQuadrature(cells, order=8):
    """Map all six faces to points and weighted outward area vectors.

    Input cells has shape (ncell, 8 or 27, 3), in m. Outputs are both
    (ncell, 6*order^2, 3), with units m and m^2, respectively.
    The area vector includes the face Jacobian, quadrature weight and orientation;
    do not multiply by another surface weight in the demagnetization operator.
    """
    degree = GeometryDegree(cells)
    b, du, dv, w, indices, orient = SurfaceRule(degree, order)
    faces = np.asarray(cells)[:, indices]
    q = np.einsum("qv,cfvd->cfqd", b, faces)
    u = np.einsum("qv,cfvd->cfqd", du, faces)
    v = np.einsum("qv,cfvd->cfqd", dv, faces)
    area = np.cross(u, v) * w[None, None, :, None] * orient[None, :, None, None]
    return q.reshape(len(cells), -1, 3), area.reshape(len(cells), -1, 3)


def MappedCentres(cells):
    """Return physical mapped reference centers, shape (ncell, 3), in m."""
    b, _ = MappedBasis(np.zeros((1, 3)), GeometryDegree(cells))
    return np.einsum("qv,cvd->cqd", b, cells)[:, 0]


def CheckMesh(cells, degree=None):
    """Sample the Jacobian and return volume and distortion diagnostics.

    Geometry is checked at 5^3 reference positions and volume quadrature nodes.
    Positive samples do not prove injectivity or exclude intercell overlap.
    """
    degree = GeometryDegree(cells) if degree is None else degree
    pts = np.array(list(itertools.product(np.linspace(-1, 1, 5), repeat=3)))
    _, d = MappedBasis(pts, degree)
    jj = np.einsum("qvk,cvd->cqdk", d, cells)
    det = np.linalg.det(jj)
    scaled = det / np.prod(np.linalg.norm(jj, axis=-2), axis=-1)
    if det.min() <= 0:
        raise ValueError("Nonpositive sampled geometry Jacobian")
    sv = np.linalg.svd(jj, compute_uv=False)
    _, w = MappedQuadrature(cells, degree, 4)
    return dict(
        cells=len(cells),
        geometry_degree=degree,
        volume_m3=float(w.sum()),
        min_sampled_scaled_jacobian=float(scaled.min()),
        max_sampled_jacobian_condition=float((sv[..., 0] / sv[..., -1]).max()),
        validity_check="5^3 points plus all quadrature nodes; not global injectivity proof",
    )


def CheckExterior(obs, cells):
    """Conservative bounding boxes and inverse mapping; ambiguous points fail.

    Q2 boxes use tensor Bernstein control points, not just the nodal bounds.
    Any failed inverse-map classification within a candidate BoxMesh is rejected.
    """
    degree = GeometryDegree(cells)
    if degree == 1:
        return CheckQ1Exterior(obs, cells)
    control = np.array(cells).reshape(-1, 3, 3, 3, 3).copy()
    for axis in (1, 2, 3):
        sl = [slice(None)] * 5
        sl[axis] = 1
        control[tuple(sl)] = 2 * np.take(control, 1, axis=axis) - 0.5 * (
            np.take(control, 0, axis=axis) + np.take(control, 2, axis=axis)
        )
    control = control.reshape(-1, 27, 3)
    low = control.min(axis=1)
    high = control.max(axis=1)
    for point in np.asarray(obs):
        candidates = np.where(np.all((point >= low) & (point <= high), axis=1))[0]
        for k in candidates:
            xi = np.zeros(3)
            scale = max(np.linalg.norm(high[k] - low[k]), 1.0)
            converged = False
            for _ in range(30):
                b, d = MappedBasis(xi[None], 2)
                res = b[0] @ cells[k] - point
                if np.linalg.norm(res) < 1e-10 * scale:
                    converged = True
                    break
                try:
                    step = np.linalg.solve(cells[k].T @ d[0], res)
                except np.linalg.LinAlgError:
                    break
                xi -= step
                if np.max(abs(xi)) > 10:
                    break
            if not converged:
                raise ValueError(
                    "Ambiguous Q2 exterior classification; inverse map failed"
                )
            if np.max(abs(xi)) <= 1 + 1e-9:
                raise ValueError("Receiver is inside/on an active Q2 cell")


def EllipsoidMesh(
    numOfIntervals=4,
    degree=1,
    axes=(100.0, 100.0, 100.0),
    centre=(0.0, 0.0, 180.0),
    rotation=None,
    innerRatio=0.45,
    radialPower=1.0,
    radialCells=None,
):
    """ELLIPSOIDMESH builds a central cube and six fitted radial blocks.

    Notes:
        Q1/Q2 sample the same sphere-to-ellipsoid mapping. The interpolated
        boundary approximates the analytic surface; integration order is separate.
        x = north, y = east, z = downward. Cells must remain nonoverlapping.
    Input:
        numOfIntervals   Positive integer lateral subdivisions per block; default 4.
        degree           Geometry degree 1 (8 nodes) or 2 (27 nodes); default 1.
        axes             Three positive ellipsoid semiaxes (m); default (100,100,100).
        centre           Three centre coordinates (m); default (0,0,180).
        rotation         Optional proper orthogonal (3,3) local-to-global matrix.
        innerRatio       Central-cube scale in (0,1/sqrt(3)); default 0.45.
        radialPower      Positive radial grading exponent; default 1.
        radialCells      Positive integer radial subdivisions; default max(n//2,1),
                         where n = numOfIntervals.
    Output:
        cells            (numOfCells,8 or 27,3) physical node coordinates in m.
    See also: TerrainMesh, CheckMesh, Grav3DFwdInCCS, Mag3DFwdInCCS.
    """
    if numOfIntervals is None:
        raise ValueError("EllipsoidMesh: numOfIntervals must be a positive integer.")
    for name, value in (
        ("numOfIntervals", numOfIntervals),
        ("radialCells", radialCells),
    ):
        if value is not None and (
            isinstance(value, (bool, np.bool_))
            or not isinstance(value, (int, np.integer))
            or value < 1
        ):
            raise ValueError(f"EllipsoidMesh: {name} must be a positive integer.")
    if isinstance(degree, (bool, np.bool_)) or degree not in (1, 2):
        raise ValueError("EllipsoidMesh: degree must be 1 or 2.")
    axes = np.asarray(axes, float)
    centre = np.asarray(centre, float)
    if axes.shape != (3,) or not np.isfinite(axes).all() or np.any(axes <= 0):
        raise ValueError("EllipsoidMesh: axes must contain three positive lengths.")
    if centre.shape != (3,) or not np.isfinite(centre).all():
        raise ValueError("EllipsoidMesh: centre must contain three finite coordinates.")
    if rotation is not None:
        rotation = np.asarray(rotation, float)
        if (
            rotation.shape != (3, 3)
            or not np.isfinite(rotation).all()
            or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-12, rtol=1e-12)
            or np.linalg.det(rotation) <= 0
        ):
            raise ValueError("EllipsoidMesh: rotation must be proper orthogonal.")
    if not 0 < innerRatio < 1 / np.sqrt(3):
        raise ValueError("Invalid inner cube ratio")
    if not np.isfinite(radialPower) or radialPower <= 0:
        raise ValueError("EllipsoidMesh: radialPower must be finite and positive.")
    numOfRadialCells = (
        max(numOfIntervals // 2, 1) if radialCells is None else radialCells
    )
    ref = SIGNS if degree == 1 else Q2_POINTS

    def BuildBlock(counts, mappingFunction, limits):
        idx = np.array(list(itertools.product(*[range(k) for k in counts])))
        low = np.array([a for a, b in limits])
        step = np.array([(b - a) / k for (a, b), k in zip(limits, counts)])
        p = low + (idx[:, None] + (ref[None] + 1) / 2) * step
        return mappingFunction(p)

    blocks = [
        BuildBlock(
            (numOfIntervals, numOfIntervals, numOfIntervals),
            lambda p: innerRatio * p,
            [(-1, 1)] * 3,
        )
    ]
    for axis in range(3):
        others = [i for i in range(3) if i != axis]
        for sign in (-1, 1):

            def MapRadialBlock(p, axis=axis, others=others, sign=sign):
                v = np.zeros_like(p)
                v[..., axis] = sign
                v[..., others[0]] = p[..., 0] * sign * (1 if axis != 1 else -1)
                v[..., others[1]] = p[..., 1]
                t = p[..., 2] ** radialPower
                scale = (1 - t) * innerRatio + t / np.linalg.norm(v, axis=-1)
                return v * scale[..., None]

            blocks.append(
                BuildBlock(
                    (numOfIntervals, numOfIntervals, numOfRadialCells),
                    MapRadialBlock,
                    [(-1, 1), (-1, 1), (0, 1)],
                )
            )
    cells = np.concatenate(blocks) * np.asarray(axes)
    rot = np.eye(3) if rotation is None else np.asarray(rotation)
    return cells @ rot.T + np.asarray(centre)
