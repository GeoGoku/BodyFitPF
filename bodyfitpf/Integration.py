"""Shared Newton kernels and Gaussian integration. Coordinates: m; z down.

Author: Tao Chen
Email: chentaosx@hotmail.com
"""

import itertools
import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.sparse.linalg import LinearOperator

G = 6.67430e-11
MU0 = 4 * np.pi * 1e-7
PAIRS = ((0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2))


def Q1Quadrature(cells, order=4):
    """Q1QUADRATURE isoparametric mapping with positive Jacobian; supports quads and hexes."""
    cells = np.asarray(cells)
    dim = cells.shape[-1]
    signs = (
        np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]])
        if dim == 2
        else np.array(
            [
                [-1, -1, -1],
                [1, -1, -1],
                [1, 1, -1],
                [-1, 1, -1],
                [-1, -1, 1],
                [1, -1, 1],
                [1, 1, 1],
                [-1, 1, 1],
            ]
        )
    )
    p, w = leggauss(order)
    grid = list(itertools.product(range(order), repeat=dim))
    points = np.array([[p[i] for i in row] for row in grid])
    weights = np.array([np.prod([w[i] for i in row]) for row in grid])
    terms = (1 + points[:, None, :] * signs[None]) / 2
    basisValues = np.prod(terms, axis=-1)
    deriv = np.stack(
        [
            np.prod(np.delete(terms, k, axis=-1), axis=-1) * signs[None, :, k] / 2
            for k in range(dim)
        ],
        axis=-1,
    )
    coordinates = np.einsum("qv,cvd->cqd", basisValues, cells)
    jacobian = np.einsum("qvk,cvd->cqdk", deriv, cells)
    det = np.linalg.det(jacobian)
    if np.any(det <= 0):
        raise ValueError("Nonpositive Q1 Jacobian")
    return coordinates, det * weights[None]


def GravKernelBlocks(
    obs,
    sources,
    weights,
    components=("gz",),
    field=(0.5, 0, 0.866025403784),
    b0Nt=50000.0,
    chunk=16,
):
    """Yield blocks (component, start, sensitivity), without allocating full kernel."""
    obs = np.asarray(obs)
    dim = obs.shape[1]
    f = np.asarray(field, float)
    f = f / np.linalg.norm(f)
    valid = (
        {"gx", "gz", "gxx", "gxz", "gzz"}
        if dim == 2
        else {
            "potential",
            "gx",
            "gy",
            "gz",
            "gxx",
            "gxy",
            "gxz",
            "gyy",
            "gyz",
            "gzz",
            "tmi",
        }
    )
    if set(components) - valid:
        raise ValueError(f"Unsupported components: {set(components)-valid}")
    index = {"x": 0, "y": 1, "z": dim - 1}
    for start in range(0, len(obs), chunk):
        r = sources[None] - obs[start : start + chunk, None, None, :]
        r2 = np.sum(r * r, axis=-1)
        if np.any(r2 == 0):
            raise ValueError("Receiver on a quadrature source")
        for comp in components:
            if comp == "potential":
                value = G / np.sqrt(r2)  # m2/s2 per kg/m3; U positive, g = grad U
            elif comp == "tmi":
                rf = np.einsum("ocqd,d->ocq", r, f)
                value = b0Nt / (4 * np.pi) * (3 * rf * rf / r2**2.5 - 1 / r2**1.5)
            elif len(comp) == 2:
                i = index[comp[1]]
                value = (
                    2 * G * r[..., i] / r2 if dim == 2 else G * r[..., i] / r2**1.5
                ) * 1e5
            else:
                i, j = index[comp[1]], index[comp[2]]
                value = (
                    (2 * G * (2 * r[..., i] * r[..., j] / r2**2 - (i == j) / r2))
                    if dim == 2
                    else G * (3 * r[..., i] * r[..., j] / r2**2.5 - (i == j) / r2**1.5)
                ) * 1e9
            yield comp, start, np.sum(value * weights[None], axis=-1)


def GravSensitivity(obs, cells, components=("gz",), order=4, **kwargs):
    q, w = Q1Quadrature(cells, order)
    result = {c: np.empty((len(obs), len(cells))) for c in components}
    for c, start, block in GravKernelBlocks(obs, q, w, components, **kwargs):
        result[c][start : start + len(block)] = block
    return result


def GravLinearOperator(obs, cells, components=("gz",), order=4, **kwargs):
    """Exact discrete transpose shares quadrature with matvec; source cache only."""
    q, w = Q1Quadrature(cells, order)
    nobs, nmodel = len(obs), len(cells)
    positions = {c: i for i, c in enumerate(components)}

    def ApplyForward(model):
        out = np.zeros((len(components), nobs))
        for c, start, b in GravKernelBlocks(obs, q, w, components, **kwargs):
            out[positions[c], start : start + len(b)] = b @ model
        return out.ravel()

    def ApplyTranspose(data):
        data = np.asarray(data).reshape(len(components), nobs)
        out = np.zeros(nmodel)
        for c, start, b in GravKernelBlocks(obs, q, w, components, **kwargs):
            out += b.T @ data[positions[c], start : start + len(b)]
        return out

    return LinearOperator(
        (len(components) * nobs, nmodel),
        matvec=ApplyForward,
        rmatvec=ApplyTranspose,
        dtype=float,
    )


def EvaluateCells(obs, cells, properties, order, magnetic=False):
    """Map quadrature to physical coordinates before evaluating the common kernel."""
    from bodyfitpf.Mesh import MappedQuadrature, GeometryDegree

    q, w = MappedQuadrature(cells, GeometryDegree(cells), order)
    return EvaluateQuadrature(obs, q, w, properties, magnetic)


def EvaluateQuadrature(
    obs, sourcePoints, volumeWeights, sourceProperties, magnetic=False
):
    """Accumulate ten independent physical outputs in bounded blocks.

    q and w have shapes (ncell, nquad, 3) and (ncell, nquad); w includes
    the physical Jacobian and reference weights. Columns are potential,
    the three vector entries and the six symmetric tensor entries in PAIRS.
    The factor 100 is mu0/(4*pi) times 1e9 for nT conversion.
    """
    fieldValues = np.zeros((len(obs), 10))
    for i in range(0, len(obs), 8):
        for j in range(0, len(sourcePoints), 48):
            offset = sourcePoints[None, j : j + 48] - obs[i : i + 8, None, None, :]
            distanceSquared = np.einsum("ocqd,ocqd->ocq", offset, offset)
            if np.any(distanceSquared == 0):
                raise ValueError("Receiver coincides with quadrature point")
            inverseDistance = 1 / np.sqrt(distanceSquared)
            inverseCube = inverseDistance / distanceSquared
            inverseFifth = inverseCube / distanceSquared
            sourceWeights = volumeWeights[None, j : j + 48]
            if magnetic:
                cellMagnetization = sourceProperties[None, j : j + 48, None, :]
                projection = np.sum(offset * cellMagnetization, axis=-1)
                kernelValues = [-projection * inverseCube / (4 * np.pi)]
                kernelValues += [
                    100
                    * (
                        3 * offset[..., k] * projection * inverseFifth
                        - cellMagnetization[..., k] * inverseCube
                    )
                    for k in range(3)
                ]
                kernelValues += [
                    100
                    * (
                        15
                        * offset[..., a]
                        * offset[..., b]
                        * projection
                        * inverseFifth
                        / distanceSquared
                        - 3
                        * (
                            (a == b) * projection
                            + offset[..., a] * cellMagnetization[..., b]
                            + offset[..., b] * cellMagnetization[..., a]
                        )
                        * inverseFifth
                    )
                    for a, b in PAIRS
                ]
            else:
                sourceWeights = sourceWeights * sourceProperties[None, j : j + 48, None]
                kernelValues = [G * inverseDistance] + [
                    G * 1e5 * offset[..., k] * inverseCube for k in range(3)
                ]
                kernelValues += [
                    G
                    * 1e9
                    * (
                        3 * offset[..., a] * offset[..., b] * inverseFifth
                        - (a == b) * inverseCube
                    )
                    for a, b in PAIRS
                ]
            for k, v in enumerate(kernelValues):
                fieldValues[i : i + 8, k] += np.sum(v * sourceWeights, axis=(1, 2))
    return fieldValues


def PackResponse(fieldValues, magnetic=False):
    """Restore the full symmetric tensor and attach physical-unit field names."""
    gradient = np.empty((len(fieldValues), 3, 3))
    for k, (i, j) in enumerate(PAIRS):
        gradient[:, i, j] = gradient[:, j, i] = fieldValues[:, 4 + k]
    if magnetic:
        return dict(
            potential_A=fieldValues[:, 0],
            field_nT=fieldValues[:, 1:4],
            gradient_nT_m=gradient,
        )
    return dict(
        potential_m2_s2=fieldValues[:, 0],
        gravity_mGal=fieldValues[:, 1:4],
        gradient_E=gradient,
    )


def PrepareSources(obs, cells, properties, magnetic, check):
    """Normalize array shapes and discard zero-property cells before exterior checks."""
    from bodyfitpf.Mesh import CheckQ1Mesh

    obsPoints = np.asarray(obs, float)
    cells = np.asarray(cells, float)
    cellProperties = np.asarray(properties, float)
    if (
        obsPoints.ndim != 2
        or obsPoints.shape[1] != 3
        or not np.all(np.isfinite(obsPoints))
    ):
        raise ValueError("Observations must be finite (nobs,3)")
    from bodyfitpf.Mesh import GeometryDegree, CheckMesh, CheckExterior

    degree = GeometryDegree(cells)
    cellProperties = np.broadcast_to(
        cellProperties, (len(cells), 3) if magnetic else (len(cells),)
    ).copy()
    if not np.all(np.isfinite(cellProperties)):
        raise ValueError("Non-finite source property")
    indOfActiveCells = (
        np.any(cellProperties != 0, axis=1) if magnetic else cellProperties != 0
    )
    cells, cellProperties = cells[indOfActiveCells], cellProperties[indOfActiveCells]
    if check and len(cells):
        if degree == 1:
            CheckQ1Mesh(cells)
        else:
            CheckMesh(cells, degree)
        CheckExterior(obsPoints, cells)
    return obsPoints, cells, cellProperties
