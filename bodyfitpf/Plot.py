"""Plot model geometry and selected response components for runnable examples.

Author: Tao Chen
Email: chentaosx@hotmail.com
"""

from pathlib import Path
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from .Mesh import FACES, MappedCentres
from .FileIO import ObservationPoints


def PlotExample(model, obs, fileName, magnetic=False):
    """PLOTEXAMPLE saves model and response panels without blocking execution.

    Input: model and obs follow the public forward API; fileName is a PNG path.
    Output: PNG figure. All computed components remain available in the TXT file.
    Display uses x/north, y/east and z/down; the model depth axis is reversed.
    """
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "DejaVu Serif"],
            "font.size": 9,
        }
    )
    fileName = Path(fileName)
    fileName.parent.mkdir(parents=True, exist_ok=True)
    points, obsShape = ObservationPoints(obs)
    figure = plt.figure(figsize=(10, 7), layout="constrained")
    axes = [figure.add_subplot(2, 2, 1, projection="3d")]
    axes.extend(figure.add_subplot(2, 2, i) for i in range(2, 5))

    # Show the mapped nodes and cell centres; Q2 edges are drawn through midpoints.
    nodes = np.asarray(model.cells)
    centres = MappedCentres(nodes)
    axes[0].scatter(centres[:, 1], centres[:, 0], centres[:, 2], s=4, color="#b78a53")
    if nodes.shape[1] == 8:
        faces = nodes[:, FACES].reshape(-1, 4, 3)
        axes[0].add_collection3d(
            Poly3DCollection(
                faces[:, :, [1, 0, 2]],
                facecolor="#e8bc79",
                edgecolor="#795937",
                linewidth=0.15,
                alpha=0.12,
            )
        )
    else:
        edges = []
        for cell in nodes.reshape(-1, 3, 3, 3, 3):
            for axis in range(3):
                for first in (0, 2):
                    for second in (0, 2):
                        index = [first, second]
                        index.insert(axis, slice(None))
                        edges.append(cell[tuple(index)])
        from mpl_toolkits.mplot3d.art3d import Line3DCollection

        axes[0].add_collection3d(
            Line3DCollection(
                np.asarray(edges)[:, :, [1, 0, 2]],
                colors="#795937",
                linewidths=0.2,
                alpha=0.5,
            )
        )
    axes[0].scatter(points[:, 1], points[:, 0], points[:, 2], s=2, color="#0072b2")
    axes[0].auto_scale_xyz(
        np.r_[nodes[:, :, 1].ravel(), points[:, 1]],
        np.r_[nodes[:, :, 0].ravel(), points[:, 0]],
        np.r_[nodes[:, :, 2].ravel(), points[:, 2]],
    )
    axes[0].set(xlabel="East (m)", ylabel="North (m)", zlabel="Depth (m)")
    axes[0].invert_zaxis()
    axes[0].set_box_aspect(
        [
            abs(np.diff(axes[0].get_xlim())[0]),
            abs(np.diff(axes[0].get_ylim())[0]),
            abs(np.diff(axes[0].get_zlim())[0]),
        ]
    )
    axes[0].grid(False)
    for axis in (axes[0].xaxis, axes[0].yaxis, axes[0].zaxis):
        axis.set_pane_color((1, 1, 1, 0))
        axis.pane.set_edgecolor((1, 1, 1, 0))
    if magnetic:
        panels = [
            (obs.field[..., 2], "Bz (nT)"),
            (obs.gradient[..., 2, 2], "Czz (nT/m)"),
            (
                obs.deltaT if hasattr(obs, "deltaT") else obs.potential,
                "Exact DeltaT (nT)" if hasattr(obs, "deltaT") else "Potential (A)",
            ),
        ]
    else:
        panels = [
            (obs.potential, "Potential (m$^2$/s$^2$)"),
            (obs.gravity[..., 2], "gz (mGal)"),
            (obs.gradient[..., 2, 2], "Tzz (E)"),
        ]
    for ax, (values, label) in zip(axes[1:], panels):
        if len(obsShape) == 2 and min(obsShape) > 1:
            image = ax.pcolormesh(
                points[:, 1].reshape(obsShape),
                points[:, 0].reshape(obsShape),
                values,
                shading="auto",
                cmap="RdBu_r",
            )
            ax.set(xlabel="East (m)", ylabel="North (m)", aspect="equal")
            colorAxes = ax.inset_axes([1.05, 0, 0.04, 1])
            figure.colorbar(image, cax=colorAxes).set_label(label)
        else:
            distance = np.linalg.norm(points - points[0], axis=1)
            ax.plot(distance, np.ravel(values), color="#0072b2")
            ax.set(xlabel="Profile distance (m)", ylabel=label)
            ax.grid(alpha=0.2)
    figure.savefig(fileName, dpi=180)
    plt.close(figure)
