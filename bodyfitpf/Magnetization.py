"""Cell-centered integral-equation magnetization on Q1/Q2 hexahedra.

The surface integral includes self and mutual interactions for constant
magnetization in each cell. Material response is linear with prescribed
remanence, and the internal field is evaluated at mapped cell centers.

Author: Tao Chen
Email: chentaosx@hotmail.com
"""

import time
import numpy as np
from scipy.sparse.linalg import LinearOperator, gmres
from scipy.spatial.transform import Rotation
from bodyfitpf.Integration import MU0
from bodyfitpf.Mesh import (
    CheckMesh,
    MappedSurfaceQuadrature,
    MappedCentres,
    GeometryDegree,
)


def Mag3DMagnetizationInCCS(model, includeDemag=True, order=10, rtol=1e-10):
    """MAG3DMAGNETIZATIONINCCS calculates cell magnetization in Cartesian coordinates.

    Notes:
        Solves (I - X D) M = X H0 + Mr, with X the assembled susceptibility.
        Linear anisotropy, prescribed remanence and self-demagnetization can be
        enabled separately or combined. Hysteresis and saturation are excluded.
    Input:
        model.cells           (numOfCells, 8 or 27, 3), m; z positive down.
        model.susceptibility  Scalar, (numOfCells,), (3,3) or (numOfCells,3,3), SI.
        model.background      (3,) or (numOfCells,3), nT at source cells.
        model.remanence       Optional (3,) or (numOfCells,3), A/m; default zero.
        includeDemag          Include self and mutual interactions, default True.
        order                 Base surface Gauss order, default 10.
        rtol                  Relative linear-solver tolerance, default 1e-10.
    Output:
        (model, solveInfo)     A copy with model.magnetization (numOfCells,3), A/m;
                              solveInfo reports residuals and convergence.
    See also: SusceptibilityTensor, Mag3DFwdInCCS.
    """
    from types import SimpleNamespace

    magnetization, solveInfo = SolveMagnetization(
        model.cells,
        model.susceptibility,
        model.background,
        getattr(model, "remanence", (0, 0, 0)),
        demag=includeDemag,
        order=order,
        rtol=rtol,
    )
    result = SimpleNamespace(**vars(model))
    result.magnetization = magnetization
    return result, solveInfo


def SusceptibilityTensor(principal, anglesDeg=(0, 0, 0)):
    """SUSCEPTIBILITYTENSOR rotates material principal susceptibilities.

    Notes:
        Material axes are independent of cell directions. The rotation is
        active extrinsic xyz, mapping material coordinates to physical axes.
    Input:
        principal   Three finite dimensionless SI susceptibilities > -1.
        anglesDeg  Three xyz Euler angles in degrees; default (0, 0, 0).
    Output:
        Symmetric (3, 3) tensor Q @ diag(principal) @ Q.T.
        Eigenvalues of I + chi are positive; experiments use positive chi.
    See also: SolveMagnetization.
    """
    principal = np.asarray(principal, float)
    if (
        principal.shape != (3,)
        or not np.all(np.isfinite(principal))
        or np.min(principal) <= -1
    ):
        raise ValueError("Three finite principal susceptibilities > -1 required")
    anglesDeg = np.asarray(anglesDeg, float)
    if anglesDeg.shape != (3,) or not np.all(np.isfinite(anglesDeg)):
        raise ValueError("Three finite xyz rotation angles required")
    q = Rotation.from_euler("xyz", anglesDeg, degrees=True).as_matrix()
    return q @ np.diag(principal) @ q.T


def CellSusceptibility(chi, numOfCells):
    """Broadcast scalar, cellwise scalar or tensor susceptibility to (n, 3, 3).

    chi is dimensionless SI. Finite symmetric tensors with positive definite
    permeability I + chi are required. A shape (n,) input means n isotropic
    cell values, not material principal values; use susceptibility for the latter.
    """
    chiTensor = np.asarray(chi, float)
    if chiTensor.ndim == 0:
        chiTensor = np.broadcast_to(
            float(chiTensor) * np.eye(3), (numOfCells, 3, 3)
        ).copy()
    elif chiTensor.shape == (numOfCells,):
        chiTensor = chiTensor[:, None, None] * np.eye(3)
    else:
        chiTensor = np.broadcast_to(chiTensor, (numOfCells, 3, 3)).copy()
    if not np.all(np.isfinite(chiTensor)) or not np.allclose(
        chiTensor, chiTensor.transpose(0, 2, 1), atol=1e-13, rtol=1e-12
    ):
        raise ValueError("Finite symmetric susceptibility tensors required")
    if np.any(np.linalg.eigvalsh(chiTensor) <= -1):
        raise ValueError("Permeability must be positive definite")
    return chiTensor


def DemagOperator(cells, order=10, maxMemoryMb=512, refineNear=True, nearAtol=1e-8):
    """DEMAGOPERATOR assembles the internal surface-integral operator.

    Notes:
        H_demag = D M at mapped cell centers, including each cell's self term.
        Magnetization is cellwise constant. This is center collocation.
        Dense storage is 72*ncell^2 bytes before temporary arrays and overhead.
    Input:
        cells          (ncell, 8, 3) or (ncell, 27, 3) nodes, m.
        order          Base face Gauss order per direction; default 10.
        maxMemoryMb  Approximate working-memory limit, decimal MB; default 512.
        refineNear    Increase face order for near pairs; default True.
        nearAtol      Absolute dimensionless H/M block tolerance; default 1e-8.
    Output:
        (D, info): D is (3*ncell, 3*ncell), with adjacent xyz entries per cell.
        info records assembly time, storage, near-pair work and trace checks.
        Far pairs retain the base order and require independent order checks.
    See also: SolveMagnetization, MappedSurfaceQuadrature.
    """
    if (
        isinstance(order, (bool, np.bool_))
        or not isinstance(order, (int, np.integer))
        or order < 1
    ):
        raise ValueError("Surface quadrature order must be a positive integer")
    if not np.isfinite(maxMemoryMb) or maxMemoryMb <= 0:
        raise ValueError("Memory limit must be finite and positive")
    if not np.isfinite(nearAtol) or nearAtol <= 0:
        raise ValueError("Near-pair tolerance must be finite and positive")
    cells = np.asarray(cells, float)
    GeometryDegree(cells)
    numOfCells = len(cells)
    if numOfCells == 0:
        raise ValueError("At least one magnetic cell is required")
    CheckMesh(cells)
    needed = (
        9 * numOfCells * numOfCells * 8
        + max(1, numOfCells) * 6 * order**2 * 3 * 8 * 2
        + 32 * 12 * 6 * order**2 * 3 * 8 * 3
        + (24 * 6 * 56**2 * 3 * 8 * 5 if refineNear else 0)
    ) / 1e6
    if needed > maxMemoryMb:
        raise MemoryError(
            f"Demag operator needs about {needed:.1f} MB; limit {maxMemoryMb}"
        )
    SurfaceQuadrature = MappedSurfaceQuadrature
    start = time.perf_counter()
    sourcePoints, areaWeights = SurfaceQuadrature(cells, order)
    cellCentres = MappedCentres(cells)
    demagMtx = np.empty((numOfCells, 3, numOfCells, 3))
    for i in range(0, numOfCells, 12):
        for j in range(0, numOfCells, 32):
            offset = (
                sourcePoints[None, j : j + 32] - cellCentres[i : i + 12, None, None, :]
            )
            distanceSquared = np.sum(offset * offset, axis=-1)
            if np.any(distanceSquared == 0):
                raise ValueError("Collocation centre lies on a source face")
            kernel = -offset / distanceSquared[..., None] ** 1.5 / (4 * np.pi)
            demagMtx[i : i + 12, :, j : j + 32, :] = np.einsum(
                "ocqi,cqj->oicj", kernel, areaWeights[j : j + 32], optimize=True
            )
    refinements = 0
    maxOrder = order
    maxChange = 0.0
    if refineNear:
        # Reintegrate geometrically near pairs, including the self term. The
        # criterion is componentwise absolute error in dimensionless H/M.
        # Far pairs retain the base order and are checked by independent runs.
        radius = np.max(
            np.linalg.norm(cells - cellCentres[:, None, :], axis=-1), axis=1
        )
        levels = sorted(set([order + 4, order + 10, 28, 40, 56, 80, 112]))
        levels = [qorder for qorder in levels if qorder > order]
        for i, point in enumerate(cellCentres):
            near = np.where(np.linalg.norm(cellCentres - point, axis=1) < 2.5 * radius)[
                0
            ]
            previous = demagMtx[i, :, near, :].copy()
            for qorder in levels:
                if not len(near):
                    break
                current = np.empty((len(near), 3, 3))
                nearChunk = max(1, min(24, int(24 * (56 / qorder) ** 2)))
                for startNear in range(0, len(near), nearChunk):
                    indices = near[startNear : startNear + nearChunk]
                    qn, an = SurfaceQuadrature(cells[indices], qorder)
                    rr = qn - point
                    radius2 = np.sum(rr * rr, axis=-1)
                    current[startNear : startNear + nearChunk] = -np.einsum(
                        "cqi,cqj->cij",
                        rr / radius2[..., None] ** 1.5,
                        an,
                        optimize=True,
                    ) / (4 * np.pi)
                change = np.max(abs(current - previous), axis=(1, 2))
                good = change <= nearAtol
                maxOrder = max(maxOrder, qorder)
                refinements += len(near)
                if np.any(good):
                    maxChange = max(maxChange, float(change[good].max()))
                demagMtx[i, :, near, :] = current
                near = near[~good]
                previous = current[~good]
            if len(near):
                raise RuntimeError(
                    f"Near-pair surface integration did not converge: target {i}, sources {near.tolist()}, final difference {change.max()}"
                )
    demagMtx = demagMtx.reshape(3 * numOfCells, 3 * numOfCells)
    selfBlocks = np.array(
        [demagMtx[3 * k : 3 * k + 3, 3 * k : 3 * k + 3] for k in range(numOfCells)]
    )
    traceMtx = np.trace(
        demagMtx.reshape(numOfCells, 3, numOfCells, 3), axis1=1, axis2=3
    )
    return demagMtx, dict(
        order=order,
        geometry_degree=GeometryDegree(cells),
        near_refinement=refineNear,
        max_surface_order=maxOrder,
        near_pair_evaluations=refinements,
        max_accepted_near_change=maxChange,
        near_absolute_tolerance=nearAtol,
        assembly_seconds=time.perf_counter() - start,
        operator_mb=demagMtx.nbytes / 1e6,
        max_self_trace_error=float(
            np.max(abs(np.trace(selfBlocks, axis1=1, axis2=2) + 1))
        ),
        max_trace_identity_error=float(np.max(abs(traceMtx + np.eye(numOfCells)))),
    )


def SolveMagnetization(
    cells,
    chi,
    backgroundNT,
    remanence=(0, 0, 0),
    demag=True,
    operator=None,
    order=10,
    rtol=1e-10,
    maxiter=200,
):
    """SOLVEMAGNETIZATION solves the linear material equation.

    Notes:
        (I - X D) M = X H0 + Mr is solved by block-preconditioned GMRES.
        Susceptibility and remanence are prescribed; hysteresis and saturation
        are excluded. A small residual verifies the discrete solve, not accuracy.
    Input:
        cells          (ncell, 8, 3) or (ncell, 27, 3) geometry, m.
        chi            Scalar, (ncell,), (3, 3) or (ncell, 3, 3), SI.
        backgroundNT  (3,) or (ncell, 3) background induction, nT.
        remanence      (3,) or (ncell, 3), A/m; default zero.
        demag          Include magnetic interactions; default True.
        operator       Optional D assembled for exactly these cells and ordering.
        order          Base face order when constructing D; default 10.
        rtol           Relative GMRES tolerance in (0, 1); default 1e-10.
        maxiter        Positive GMRES restart-cycle limit; default 200.
    Output:
        (M, info): M is (ncell, 3), A/m. info contains convergence status,
        residual history, iteration count and available timing information.
        With demag=False, M = chi H0 + Mr without solving an interaction system.
    See also: SusceptibilityTensor, DemagOperator, CalcMagnetic.
    """
    GeometryDegree(cells)
    numOfCells = len(cells)
    if numOfCells == 0:
        raise ValueError("At least one magnetic cell is required")
    if not np.isfinite(rtol) or rtol <= 0 or rtol >= 1:
        raise ValueError(
            "Relative solver tolerance must be finite and between zero and one"
        )
    if (
        isinstance(maxiter, (bool, np.bool_))
        or not isinstance(maxiter, (int, np.integer))
        or maxiter < 1
    ):
        raise ValueError("Maximum iteration count must be a positive integer")
    chiTensor = CellSusceptibility(chi, numOfCells)
    backgroundH = (
        np.broadcast_to(np.asarray(backgroundNT, float), (numOfCells, 3)) * 1e-9 / MU0
    )
    residualMagnetization = np.broadcast_to(
        np.asarray(remanence, float), (numOfCells, 3)
    ).copy()
    if not np.all(np.isfinite(backgroundH)) or not np.all(
        np.isfinite(residualMagnetization)
    ):
        raise ValueError("Non-finite magnetic inputs")
    rightHandSide = (
        np.einsum("nij,nj->ni", chiTensor, backgroundH) + residualMagnetization
    )
    if not demag:
        return rightHandSide, dict(
            demag=False, iterations=0, relative_residual=0.0, converged=True
        )
    if operator is None:
        demagMtx, assembly = DemagOperator(cells, order)
    else:
        demagMtx = np.asarray(operator, float)
        assembly = {}
        if demagMtx.shape != (3 * numOfCells, 3 * numOfCells) or not np.all(
            np.isfinite(demagMtx)
        ):
            raise ValueError("Invalid demagnetization operator")

    def ApplySystem(v):
        return (
            v.reshape(numOfCells, 3)
            - np.einsum("nij,nj->ni", chiTensor, (demagMtx @ v).reshape(numOfCells, 3))
        ).ravel()

    systemOperator = LinearOperator(
        (3 * numOfCells, 3 * numOfCells), matvec=ApplySystem, dtype=float
    )
    blocks = np.array(
        [
            np.eye(3) - chiTensor[k] @ demagMtx[3 * k : 3 * k + 3, 3 * k : 3 * k + 3]
            for k in range(numOfCells)
        ]
    )
    inverseBlocks = np.linalg.inv(blocks)
    preconditioner = LinearOperator(
        systemOperator.shape,
        matvec=lambda v: np.einsum(
            "nij,nj->ni", inverseBlocks, v.reshape(numOfCells, 3)
        ).ravel(),
        dtype=float,
    )
    history = []
    start = time.perf_counter()
    magnetization, info = gmres(
        systemOperator,
        rightHandSide.ravel(),
        M=preconditioner,
        rtol=rtol,
        atol=0.0,
        restart=min(60, 3 * numOfCells),
        maxiter=maxiter,
        callback=history.append,
        callback_type="pr_norm",
    )
    relativeResidual = np.linalg.norm(
        ApplySystem(magnetization) - rightHandSide.ravel()
    ) / max(np.linalg.norm(rightHandSide), 1e-30)
    if info != 0 or relativeResidual > max(5 * rtol, 1e-12):
        raise RuntimeError(
            f"Magnetization not converged: GMRES info={info}, residual={relativeResidual}"
        )
    return magnetization.reshape(numOfCells, 3), dict(
        demag=True,
        iterations=len(history),
        relative_residual=float(relativeResidual),
        converged=True,
        solve_seconds=time.perf_counter() - start,
        residual_history=[float(v) for v in history],
        **assembly,
    )
