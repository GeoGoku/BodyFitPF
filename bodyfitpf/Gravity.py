"""Exterior gravity potential, vector and gradient on Q1/Q2 hexahedra.

Author: Tao Chen
Email: chentaosx@hotmail.com
"""

import heapq
import numpy as np
from bodyfitpf.Integration import PrepareSources, EvaluateCells, PackResponse
from bodyfitpf.Mesh import SplitHex


def Grav3DFwdInCCS(model, obs, order=6, check=True):
    """GRAV3DFWDINCCS calculates gravity in Cartesian coordinates.

    Notes:
        1) x = north, y = east, z = downward; all coordinates are in m.
        2) U = +G integral(rho/R), g = grad(U), T_ij = d(g_i)/d(x_j).
        3) Receivers must be outside active cells; properties are cellwise constant.
    Input:
        model.cells     (numOfCells, 8 or 27, 3), Q1/Q2 nodes in m.
        model.density   Scalar or (numOfCells,), density contrast in kg/m^3.
        obs.x/y/z       Scalars or broadcastable coordinate arrays, m.
        order           Gauss points per reference axis, default 6.
        check           Check geometry and exterior stations, default True.
    Output:
        obs             A copy with potential (m^2/s^2), gravity (mGal), and
                        gradient (E). Shapes are obsShape, obsShape+(3,), and
                        obsShape+(3,3). 1 E = 1e-9 s^-2.
    See also: Mag3DFwdInCCS, SaveGravity, EllipsoidMesh.
    """
    from types import SimpleNamespace
    from .FileIO import ObservationPoints

    # Pre-process the observation coordinates without changing the input object.
    points, obsShape = ObservationPoints(obs)
    gravResp = CalcGravity(points, model.cells, model.density, order, check)

    # Restore the observation shape and attach physical response components.
    result = SimpleNamespace(**vars(obs))
    result.potential = gravResp["potential_m2_s2"].reshape(obsShape)
    result.gravity = gravResp["gravity_mGal"].reshape(obsShape + (3,))
    result.gradient = gravResp["gradient_E"].reshape(obsShape + (3, 3))
    return result


def CalcGravity(obs, cells, density, order=6, check=True):
    """CALCGRAVITY calculates exterior potential, acceleration and its gradient.

    Notes:
        Coordinates are meters in a right-handed frame with z positive down.
        Q1/Q2 specifies geometry; density is constant within each active cell.
        Increasing order changes quadrature, not the represented boundary.
    Input:
        obs       (nobs, 3) finite observation coordinates, m.
        cells     (ncell, 8, 3) Q1 or (ncell, 27, 3) Q2 nodes, m.
        density   Scalar or (ncell,) density contrast, kg/m^3; signed values allowed.
        order     Gauss points per reference axis; default 6 (order^3 per cell).
        check     Validate geometry and exterior stations; default True.
    Output:
        Dictionary with potential_m2_s2 (nobs,), gravity_mGal (nobs, 3),
        and gradient_E (nobs, 3, 3), where 1 E = 1e-9 s^-2.
        U is positive, g = grad(U), and T_ij = d(g_i)/d(x_j).
    See also: CalcMagnetic, CalcAdaptiveGravity.
    """
    obsPoints, cells, density = PrepareSources(obs, cells, density, False, check)
    return PackResponse(
        EvaluateCells(obsPoints, cells, density, order)
        if len(cells)
        else np.zeros((len(obsPoints), 10))
    )


def CalcAdaptiveGravity(obs, cells, density, atol=(1e-9, 1e-5, 1e-3), maxDepth=9):
    """CALCADAPTIVEGRAVITY controls exterior Q1 quadrature by subdivision.

    Notes:
        The maximum of the 3/5 and 5/7 order differences estimates local error.
        This estimator is empirical, not a rigorous error bound. Exceeding
        the depth or resource limit raises RuntimeError, not an unchecked result.
    Input:
        obs        (nobs, 3) exterior coordinates, m.
        cells      (ncell, 8, 3) Q1 nodes, m; Q2 is not supported here.
        density    Scalar or (ncell,) density contrast, kg/m^3.
        atol       Positive absolute U/g/T tolerances, respectively in
                   m^2/s^2, mGal and E; default (1e-9, 1e-5, 1e-3).
        maxDepth  Nonnegative subdivision limit; default 9.
    Output:
        (fields, stats): fields has the keys and shapes of gravity;
        stats records quadrature-point work, accepted patches, deepest level,
        and maximum accumulated estimated errors for the 10 stored components.
    See also: CalcGravity.
    """
    atol = np.asarray(atol, float)
    if atol.shape != (3,) or not np.all(np.isfinite(atol)) or np.any(atol <= 0):
        raise ValueError(
            "Three finite positive absolute tolerances required for U, g and T"
        )
    if (
        isinstance(maxDepth, (bool, np.bool_))
        or not isinstance(maxDepth, (int, np.integer))
        or maxDepth < 0
    ):
        raise ValueError("Maximum refinement depth must be a nonnegative integer")
    obsPoints, cells, density = PrepareSources(obs, cells, density, False, True)
    if cells.shape[1] != 8:
        raise ValueError("Adaptive subdivision currently supports Q1 cells only")
    tolerance = np.r_[atol[0], np.repeat(atol[1], 3), np.repeat(atol[2], 6)]
    if np.any(tolerance <= 0):
        raise ValueError("Positive absolute tolerances required")
    stats = dict(evaluated_points=0, accepted_patches=0, max_depth=0)
    fieldValues = np.zeros((len(obsPoints), 10))
    estimates = fieldValues.copy()

    def EvaluatePatch(point, cell, rho, depth):
        vals = []
        for order in (3, 5, 7):
            vals.append(
                EvaluateCells(point[None], cell[None], np.array([rho]), order)[0]
            )
            stats["evaluated_points"] += order**3
        err = np.maximum(abs(vals[2] - vals[1]), abs(vals[1] - vals[0]))
        stats["max_depth"] = max(stats["max_depth"], depth)
        return vals[2], err

    for i, point in enumerate(obsPoints):
        heap = []
        serial = 0
        for cell, rho in zip(cells, density):
            a, e = EvaluatePatch(point, cell, rho, 0)
            fieldValues[i] += a
            estimates[i] += e
            heapq.heappush(
                heap, (-float(np.max(e / tolerance)), serial, cell, rho, 0, a, e)
            )
            serial += 1
        while np.any(estimates[i] > tolerance):
            _, _, cell, rho, depth, old, oldError = heapq.heappop(heap)
            if depth == maxDepth:
                raise RuntimeError("Adaptive gravity failed tolerance at maximum depth")
            if len(heap) > 200000:
                raise RuntimeError("Adaptive gravity exceeded patch limit")
            fieldValues[i] -= old
            estimates[i] -= oldError
            for child in SplitHex(cell):
                a, e = EvaluatePatch(point, child, rho, depth + 1)
                fieldValues[i] += a
                estimates[i] += e
                heapq.heappush(
                    heap,
                    (
                        -float(np.max(e / tolerance)),
                        serial,
                        child,
                        rho,
                        depth + 1,
                        a,
                        e,
                    ),
                )
                serial += 1
            estimates[i] = np.maximum(estimates[i], 0)
        stats["accepted_patches"] += len(heap)
    stats["max_estimated_absolute_errors"] = (
        estimates.max(axis=0).tolist() if len(obsPoints) else [0.0] * 10
    )
    return PackResponse(fieldValues), stats
