"""Read and write plain-text models, stations and field values.

Author: Tao Chen
Email: chentaosx@hotmail.com
"""

from pathlib import Path
from types import SimpleNamespace
import numpy as np


def ObservationPoints(obs):
    """OBSERVATIONPOINTS broadcasts x/north, y/east and z/down coordinates in m.

    Input: obs is a SimpleNamespace with finite scalar or array x, y, z fields.
    Output: (points, obsShape), with points of shape (numOfStations, 3).
    The public forward functions restore obsShape in every output component.
    """
    coordinates = np.broadcast_arrays(
        np.asarray(obs.x, float), np.asarray(obs.y, float), np.asarray(obs.z, float)
    )
    if not all(np.isfinite(value).all() for value in coordinates):
        raise ValueError("ObservationPoints: coordinates must be finite.")
    return np.stack(coordinates, axis=-1).reshape(-1, 3), coordinates[0].shape


def SaveTable(fileName, values, columns, fmt="%.17g"):
    """SAVETABLE writes a numeric TXT table with column names and units.

    Input: fileName is a path; values is a 2-D numeric array; columns is a string.
    Output: the path to the saved file. Float64 values retain 17 significant digits.
    """
    fileName = Path(fileName)
    fileName.parent.mkdir(parents=True, exist_ok=True)
    np.savetxt(fileName, values, fmt=fmt, delimiter="\t", header=columns)
    return fileName


def SaveModel(model, outputDir):
    """SAVEMODEL writes geometry and available cell properties to TXT files.

    Notes:
        Coordinates are x/north, y/east, z/down in m. Node/cell IDs are zero based.
        Node order follows mesh.SIGNS (Q1) or mesh.Q2_POINTS (Q2).
    Input:
        model.cells           (numOfCells, 8 or 27, 3), m.
        model.density         Optional scalar or (numOfCells,), kg/m^3.
        model.magnetization   Optional (3,) or (numOfCells, 3), A/m.
        model.susceptibility  Optional scalar, cell scalars, or 3-by-3 tensors, SI.
        model.remanence        Optional (3,) or (numOfCells, 3), A/m.
        model.background       Optional (3,) or (numOfCells, 3), nT.
    Output:
        ModelNodes.txt, ModelCells.txt and available property tables in outputDir.
    See also: LoadModel, SaveGravity, SaveMagnetic.
    """
    from .Magnetization import CellSusceptibility

    outputDir = Path(outputDir)
    cells = np.asarray(model.cells, float)
    numOfCells, numOfNodes, _ = cells.shape
    nodes, connectivity = np.unique(cells.reshape(-1, 3), axis=0, return_inverse=True)
    SaveTable(
        outputDir / "ModelNodes.txt",
        np.c_[np.arange(len(nodes)), nodes],
        "nodeId\tx(m)\ty(m)\tz(m)",
    )
    SaveTable(
        outputDir / "ModelCells.txt",
        np.c_[np.arange(numOfCells), connectivity.reshape(numOfCells, numOfNodes)],
        "cellId\t" + "\t".join(f"node{i}" for i in range(numOfNodes)),
    )
    properties = [np.arange(numOfCells)]
    columns = ["cellId"]
    if hasattr(model, "density"):
        properties.append(np.broadcast_to(model.density, (numOfCells,)))
        columns.append("density(kg/m^3)")
    for name, unit in [
        ("magnetization", "A/m"),
        ("remanence", "A/m"),
        ("background", "nT"),
    ]:
        if hasattr(model, name):
            value = np.broadcast_to(getattr(model, name), (numOfCells, 3))
            properties.extend(value.T)
            columns.extend(f"{name}{axis}({unit})" for axis in "XYZ")
    if hasattr(model, "susceptibility"):
        value = CellSusceptibility(model.susceptibility, numOfCells)
        properties.extend(value.reshape(numOfCells, 9).T)
        columns.extend(f"chi{a}{b}(SI)" for a in "XYZ" for b in "XYZ")
    SaveTable(
        outputDir / "ModelProperties.txt",
        np.column_stack(properties),
        "\t".join(columns),
    )


def LoadModel(inputDir):
    """LOADMODEL restores the TXT model written by SaveModel, including properties.

    Input: inputDir contains ModelNodes.txt, ModelCells.txt and ModelProperties.txt.
    Output: a SimpleNamespace with cells and the saved physical properties.
    Cell and node IDs must be sequential, zero based, and in ascending order.
    """
    inputDir = Path(inputDir)
    nodes = np.loadtxt(inputDir / "ModelNodes.txt", ndmin=2)
    cells = np.loadtxt(inputDir / "ModelCells.txt", ndmin=2)
    properties = np.loadtxt(inputDir / "ModelProperties.txt", ndmin=2)
    for table, name in [(nodes, "nodes"), (cells, "cells"), (properties, "properties")]:
        if not np.array_equal(table[:, 0], np.arange(len(table))):
            raise ValueError(
                f"LoadModel: {name} IDs must be sequential and zero based."
            )
    indices = cells[:, 1:]
    if (
        len(properties) != len(cells)
        or not np.all(indices == indices.astype(int))
        or np.any(indices < 0)
        or np.any(indices >= len(nodes))
    ):
        raise ValueError("LoadModel: invalid connectivity or property count.")
    model = SimpleNamespace(cells=nodes[indices.astype(int), 1:])
    columns = (
        (inputDir / "ModelProperties.txt")
        .read_text()
        .splitlines()[0]
        .lstrip("# ")
        .split()
    )
    if "density(kg/m^3)" in columns:
        model.density = properties[:, columns.index("density(kg/m^3)")]
    for name, unit in [
        ("magnetization", "A/m"),
        ("remanence", "A/m"),
        ("background", "nT"),
    ]:
        keys = [f"{name}{axis}({unit})" for axis in "XYZ"]
        if keys[0] in columns:
            setattr(model, name, properties[:, [columns.index(key) for key in keys]])
    if "chiXX(SI)" in columns:
        keys = [f"chi{a}{b}(SI)" for a in "XYZ" for b in "XYZ"]
        model.susceptibility = properties[
            :, [columns.index(key) for key in keys]
        ].reshape(-1, 3, 3)
    return model


def SaveGravity(obs, fileName, fmt="%.17g"):
    """SAVEGRAVITY saves xyz, U, gx/gy/gz and six independent tensor components.

    Input: obs is the result of Grav3DFwdInCCS; fileName is a TXT path.
    Output: columns in m, m^2/s^2, mGal and E, respectively; 1 E = 1e-9 s^-2.
    Rows follow the flattened observation-coordinate order.
    """
    points, _ = ObservationPoints(obs)
    tensor = np.asarray(obs.gradient).reshape(-1, 3, 3)
    pairs = [(0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2)]
    values = np.column_stack(
        [
            points,
            np.ravel(obs.potential),
            np.asarray(obs.gravity).reshape(-1, 3),
            *[tensor[:, i, j] for i, j in pairs],
        ]
    )
    return SaveTable(
        fileName,
        values,
        "x(m) y(m) z(m) U(m^2/s^2) gx(mGal) gy(mGal) gz(mGal) "
        "Txx(E) Txy(E) Txz(E) Tyy(E) Tyz(E) Tzz(E)",
        fmt=fmt,
    )


def SaveMagnetic(obs, fileName, fmt="%.17g", includeLinear=False):
    """SAVEMAGNETIC saves xyz, magnetic potential, B, gradient and total field.

    Input: obs is the result of Mag3DFwdInCCS; fileName is a TXT path.
    Output: m, A, nT, nT/m; optional exact/linear DeltaT columns are in nT.
    """
    points, _ = ObservationPoints(obs)
    tensor = np.asarray(obs.gradient).reshape(-1, 3, 3)
    pairs = [(0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2)]
    values = [
        points,
        np.ravel(obs.potential),
        np.asarray(obs.field).reshape(-1, 3),
        *[tensor[:, i, j] for i, j in pairs],
    ]
    columns = (
        "x(m) y(m) z(m) phi(A) Bx(nT) By(nT) Bz(nT) "
        "Cxx(nT/m) Cxy(nT/m) Cxz(nT/m) Cyy(nT/m) Cyz(nT/m) Czz(nT/m)"
    )
    if hasattr(obs, "deltaT"):
        values.append(np.ravel(obs.deltaT))
        columns += " DeltaT(nT)"
        if includeLinear:
            values.append(np.ravel(obs.deltaTLinear))
            columns += " DeltaTLinear(nT)"
    return SaveTable(fileName, np.column_stack(values), columns, fmt=fmt)



def LoadStations(fileName):
    """LOADSTATIONS reads three columns: x (north), y (east), z (down), in m."""
    points = np.loadtxt(fileName, ndmin=2)
    if points.shape[1] != 3 or not len(points) or not np.isfinite(points).all():
        raise ValueError("LoadStations: expected finite x, y, z columns in metres.")
    return SimpleNamespace(x=points[:, 0], y=points[:, 1], z=points[:, 2])
