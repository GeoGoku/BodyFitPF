"""Exterior magnetic potential, field, gradient and exact total-field anomaly.

Author: Tao Chen
Email: chentaosx@hotmail.com
"""

import itertools
import numpy as np
from bodyfitpf.Integration import PrepareSources, EvaluateCells, PackResponse, PAIRS


def Mag3DFwdInCCS(model, obs, order=6, check=True, background=None):
    """MAG3DFWDINCCS calculates exterior magnetic responses in Cartesian coordinates.

    Notes:
        1) x = north, y = east, z = downward; coordinates are in m.
        2) H = -grad(phi), B = mu0 H in nonmagnetic observation space.
        3) DeltaT = |B0 + B| - |B0| is evaluated without the projection approximation.
    Input:
        model.cells          (numOfCells, 8 or 27, 3), Q1/Q2 nodes in m.
        model.magnetization  (3,) or (numOfCells, 3), A/m.
        obs.x/y/z            Broadcastable observation-coordinate arrays in m.
        order                Gauss points per reference axis, default 6.
        check                Check geometry and exterior stations, default True.
        background           Optional (3,) or obsShape+(3,) station background, nT.
                             Supply this explicitly; cell background is not reused.
    Output:
        obs                  A copy with potential (A), field (nT), gradient (nT/m).
                             Shapes: obsShape, obsShape+(3,), obsShape+(3,3).
                             With background, also deltaT and deltaTLinear (nT).
    See also: Mag3DMagnetizationInCCS, SaveMagnetic, Grav3DFwdInCCS.
    """
    from types import SimpleNamespace
    from .FileIO import ObservationPoints

    points, obsShape = ObservationPoints(obs)
    magResp = CalcMagnetic(points, model.cells, model.magnetization, order, check)
    result = SimpleNamespace(**vars(obs))
    result.potential = magResp["potential_A"].reshape(obsShape)
    result.field = magResp["field_nT"].reshape(obsShape + (3,))
    result.gradient = magResp["gradient_nT_m"].reshape(obsShape + (3, 3))
    if background is not None:
        stationBackground = np.broadcast_to(
            np.asarray(background, float), obsShape + (3,)
        )
        totalResp = CalcTotalField(result.field, stationBackground)
        result.deltaT = totalResp["exact_nT"]
        result.deltaTLinear = totalResp["linear_nT"]
    return result


def CalcMagnetic(obs, cells, magnetization, order=6, check=True):
    """CALCMAGNETIC calculates exterior fields for prescribed magnetization.

    Notes:
        The observation region is nonmagnetic and outside active source cells.
        All derivatives are with respect to physical observation coordinates.
        Use SolveMagnetization first when self-demagnetization is required.
    Input:
        obs            (nobs, 3) coordinates, m; z is positive down.
        cells          (ncell, 8, 3) or (ncell, 27, 3) geometry nodes, m.
        magnetization  A vector or array broadcastable to (ncell, 3), A/m.
        order          Gauss points per reference axis; default 6.
        check          Validate geometry and exterior stations; default True.
    Output:
        potential_A (nobs,), field_nT (nobs, 3), and
        gradient_nT_m (nobs, 3, 3) in a dictionary.
        H = -grad(phi); B = mu0 H; C_ik = d(B_i)/d(x_k).
    See also: CalcMagneticScenarios, SolveMagnetization, CalcTotalField.
    """
    obsPoints, cells, cellMagnetization = PrepareSources(
        obs, cells, magnetization, True, check
    )
    fieldValues = (
        EvaluateCells(obsPoints, cells, cellMagnetization, order, True)
        if len(cells)
        else np.zeros((len(obsPoints), 10))
    )
    return PackResponse(fieldValues, True)


def CalcMagneticScenarios(obs, cells, magnetizations, order=7, check=True):
    """CALCMAGNETICSCENARIOS evaluates multiple prescribed magnetizations.

    Notes:
        Integrated Newton derivatives are shared within station/source blocks.
        The full station-by-cell sensitivity matrix is not stored.
    Input:
        obs             (nobs, 3) exterior observation coordinates, m.
        cells           (ncell, 8, 3) or (ncell, 27, 3) nodes, m.
        magnetizations  (nscenario, ncell, 3) cell magnetizations, A/m.
        order           Gauss points per reference axis; default 7.
        check           Validate geometry and exterior stations; default True.
    Output:
        The keys and units of magnetics, with an initial scenario dimension:
        potential_A (nscenario, nobs), field_nT (nscenario, nobs, 3),
        gradient_nT_m (nscenario, nobs, 3, 3).
    See also: CalcMagnetic, CalcTotalField.
    """
    obsPoints = np.asarray(obs, float)
    cells = np.asarray(cells, float)
    cellMagnetizations = np.asarray(magnetizations, float)
    if (
        cellMagnetizations.ndim != 3
        or cellMagnetizations.shape[1:] != (len(cells), 3)
        or not np.all(np.isfinite(cellMagnetizations))
    ):
        raise ValueError("M must be finite (nscenario,ncell,3)")
    if (
        obsPoints.ndim != 2
        or obsPoints.shape[1] != 3
        or not np.all(np.isfinite(obsPoints))
    ):
        raise ValueError("Finite (nobs,3) observations required")
    active = np.any(cellMagnetizations != 0, axis=(0, 2))
    cells = cells[active]
    cellMagnetizations = cellMagnetizations[:, active]
    from bodyfitpf.Mesh import (
        GeometryDegree,
        CheckMesh,
        CheckExterior,
        MappedQuadrature,
    )

    degree = GeometryDegree(cells)
    if check and len(cells):
        CheckMesh(cells)
        CheckExterior(obsPoints, cells)
    numOfScenarios = len(cellMagnetizations)
    potential = np.zeros((numOfScenarios, len(obsPoints)))
    field = np.zeros((numOfScenarios, len(obsPoints), 3))
    gradient = np.zeros((numOfScenarios, len(obsPoints), 3, 3))
    if len(cells):
        q, w = MappedQuadrature(cells, degree, order)
        for i in range(0, len(obsPoints), 6):
            for j in range(0, len(cells), 32):
                offset = q[None, j : j + 32] - obsPoints[i : i + 6, None, None, :]
                distanceSquared = np.sum(offset * offset, axis=-1)
                if np.any(distanceSquared == 0):
                    raise ValueError("Receiver on quadrature source")
                inv3 = distanceSquared**-1.5
                inv5 = inv3 / distanceSquared
                inv7 = inv5 / distanceSquared
                ww = w[None, j : j + 32]
                k1 = np.sum(offset * inv3[..., None] * ww[..., None], axis=2)
                k2 = np.empty(k1.shape[:2] + (3, 3))
                k3 = np.empty(k1.shape[:2] + (3, 3, 3))
                for a, b in PAIRS:
                    v = np.sum(
                        (3 * offset[..., a] * offset[..., b] * inv5 - (a == b) * inv3)
                        * ww,
                        axis=-1,
                    )
                    k2[:, :, a, b] = k2[:, :, b, a] = v
                for a, b, k in itertools.combinations_with_replacement(range(3), 3):
                    v = np.sum(
                        (
                            15 * offset[..., a] * offset[..., b] * offset[..., k] * inv7
                            - 3
                            * (
                                (a == b) * offset[..., k]
                                + (a == k) * offset[..., b]
                                + (b == k) * offset[..., a]
                            )
                            * inv5
                        )
                        * ww,
                        axis=-1,
                    )
                    for aa, bb, kk in set(itertools.permutations((a, b, k))):
                        k3[:, :, aa, bb, kk] = v
                mm = cellMagnetizations[:, j : j + 32]
                potential[:, i : i + 6] -= np.einsum("ocj,acj->ao", k1, mm) / (
                    4 * np.pi
                )
                field[:, i : i + 6] += 100 * np.einsum("ocij,acj->aoi", k2, mm)
                gradient[:, i : i + 6] += 100 * np.einsum("ocijk,acj->aoik", k3, mm)
    return dict(potential_A=potential, field_nT=field, gradient_nT_m=gradient)


def CalcTotalField(anomalyNT, backgroundNT):
    """CALCTOTALFIELD evaluates the exact anomaly and the linear projection.

    Notes:
        The rationalized magnitude difference avoids cancellation for small
        anomalies.
    Input:
        anomalyNT     Anomalous induction, nT; last array dimension is 3.
        backgroundNT  Nonzero background induction, nT; broadcasts with anomaly.
    Output:
        exact_nT = |B0 + Ba| - |B0|, linear_nT = dot(B0, Ba)/|B0|,
        and projection_error_nT = exact_nT - linear_nT, in a dictionary.
        Output shapes equal the broadcast input shape without its final axis.
    See also: CalcMagnetic.
    """
    anomaly, background = np.broadcast_arrays(
        np.asarray(anomalyNT, float), np.asarray(backgroundNT, float)
    )
    if (
        anomaly.ndim == 0
        or anomaly.shape[-1] != 3
        or not np.all(np.isfinite(anomaly))
        or not np.all(np.isfinite(background))
    ):
        raise ValueError("Finite magnetic vectors with last dimension 3 required")
    backgroundNorm = np.linalg.norm(background, axis=-1)
    if np.any(backgroundNorm == 0):
        raise ValueError("Background field must be nonzero")
    dot = np.sum(anomaly * background, axis=-1)
    exact = (2 * dot + np.sum(anomaly * anomaly, axis=-1)) / (
        np.linalg.norm(anomaly + background, axis=-1) + backgroundNorm
    )
    linear = dot / backgroundNorm
    return dict(exact_nT=exact, linear_nT=linear, projection_error_nT=exact - linear)
