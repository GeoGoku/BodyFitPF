"""PLOTPAPERFIGURES reproduces the 20 main and 2 appendix figures.

Open this file, choose figureNumbers below, and press Run.
This reads archived numeric TXT data; it does not rerun the forward experiments.
Author: Tao Chen
Email: chentaosx@hotmail.com
"""

from pathlib import Path
import itertools
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable
from matplotlib.ticker import NullFormatter, MaxNLocator, ScalarFormatter
from mpl_toolkits.mplot3d.art3d import Poly3DCollection, Line3DCollection
from bodyfitpf.Mesh import MappedBasis, Q2_POINTS, MappedCentres, SIGNS, FACES
from paper.Data import LoadArrays, LoadRecords

# %% Select paper figures; use "all" or a list such as [1, 13, "A1"].
figureNumbers = "all"
dataDir = Path(__file__).resolve().parent / "paper" / "data"
outputDir = Path(__file__).resolve().parent / "figures"
C1, C2, C3 = "#cc6677", "#0072b2", "#e69f00"
figureRecord = []
styleRecord = []
CASES = [
    "weak_induced",
    "weak_with_remanence",
    "strong_no_demag",
    "strong_self_demag",
    "anisotropic_no_demag",
    "anisotropic_self_demag",
    "combined",
]

CASE_NAMES = [
    "Weak induced",
    "Weak + remanence",
    "Strong isotropic",
    "Strong isotropic\n+ demagnetization",
    "Anisotropic",
    "Anisotropic\n+ demagnetization",
    "Anisotropic + remanence\n+ demagnetization",
]


# %% Figure-number entry points


def PlotFigure01():
    """Generate Figure 1 from the archived paper results."""
    PlotMapping()


def PlotFigure02():
    """Generate the software workflow in Figure 2."""
    PlotWorkflow()


def PlotFigure03():
    """Generate the benchmark geometries in Figure 3."""
    PlotModels()


def PlotFigure04():
    """Generate the sphere responses in Figure 4."""
    PlotProfile("sphere", "fig04_sphere_responses")


def PlotFigure05():
    """Generate the ellipsoid gravity responses in Figure 5."""
    PlotProfile("tilted_ellipsoid", "fig05_ellipsoid_gravity_responses")


def PlotFigure06():
    """Generate Figure 6 from the archived paper results."""
    PlotProfile("", "fig06_polyhedron_gravity_responses", poly=True)


def PlotFigure07():
    """Generate Figure 7 from the archived paper results."""
    PlotIntegrationControls()


def PlotFigure08():
    """Generate Figure 8 from the archived paper results."""
    PlotProfile("mag_ellipsoid", "fig08_ellipsoid_magnetic_responses", magnetic=True)


def PlotFigure09():
    """Generate Figure 9 from the archived paper results."""
    PlotMagneticConvergence()


def PlotFigure10():
    """Generate Figure 10 from the archived paper results."""
    PlotProfile("", "fig10_polyhedron_magnetic_responses", magnetic=True, poly=True)


def PlotFigure11():
    """Generate Figure 11 from the archived paper results."""
    PlotMagneticPolyConvergence()


def PlotFigure12():
    """Generate Figure 12 from the archived paper results."""
    PlotTerrainGeometry()


def PlotFigure13():
    """Generate Figure 13 from the archived paper results."""
    PlotGravityTerrain()


def PlotFigure14():
    """Generate Figure 14 from the archived paper results."""
    PlotGravityTerrain(True)


def PlotFigure15():
    """Generate Figure 15 from the archived paper results."""
    PlotMagneticScenarios()


def PlotFigure16():
    """Generate Figure 16 from the archived paper results."""
    PlotMagneticComponents()


def PlotFigure17():
    """Generate Figure 17 from the archived paper results."""
    PlotMagneticComponents(True)


def PlotFigure18():
    """Generate Figure 18 from the archived paper results."""
    PlotExactTotalField()


def PlotFigure19():
    """Generate Figure 19 from the archived paper results."""
    PlotMagnetization()


def PlotFigure20():
    """Generate Figure 20 from the archived paper results."""
    PlotPerformance()


def PlotFigureA1():
    """Generate Figure A1 from the archived paper results."""
    PlotAllGravity()


def PlotFigureA2():
    """Generate Figure A2 from the archived paper results."""
    PlotAllGravity(True)


def RelativeError(row, key):
    return row["errors"][key]["relative_l2"] * 100


def BoundaryFaces(cells):
    fs = {}
    for cell in cells:
        for face in cell[FACES]:
            key = tuple(sorted(map(tuple, np.round(face, 7))))
            if key in fs:
                del fs[key]
            else:
                fs[key] = face
    return list(fs.values())


def SaveGravityConvergenceTable():
    """Save Table 1; all errors are relative L2 norms in percent."""
    rows = LoadRecords(dataDir / "GravityCurvedStatistics.txt")["refinement"]
    lines = ["# Body Geometry Cells Potential_percent Gravity_percent Gradient_percent"]
    for row in rows:
        errors = [RelativeError(row, key) for key in
                  ("potential_m2_s2", "gravity_mGal", "gradient_E")]
        lines.append(f"{row['shape']} Q{row['degree']} {row['cells']} "
                     + " ".join(f"{value:.7g}" for value in errors))
    (outputDir / "Table01GravityConvergence.txt").write_text(
        "\n".join(lines) + "\n", encoding="utf-8")


def PlotWorkflow():
    """Show the runnable examples, shared geometry, kernels and TXT outputs."""
    from matplotlib.patches import FancyBboxPatch
    fig, ax = plt.subplots(figsize=(7, 5.15))
    fig.subplots_adjust(left=0.01, right=0.99, bottom=0.01, top=0.99)
    ax.set(xlim=(0, 10), ylim=(0, 10)); ax.set_axis_off()
    def box(x, y, width, height, text, color="#eef3f7"):
        ax.add_patch(FancyBboxPatch((x, y), width, height,
                     boxstyle="round,pad=0.08,rounding_size=0.08",
                     facecolor=color, edgecolor="#456078", linewidth=0.8))
        ax.text(x+width/2, y+height/2, text, ha="center", va="center", fontsize=8)
    def arrow(start, end):
        ax.annotate("", xy=end, xytext=start,
                    arrowprops=dict(arrowstyle="->", color="#456078", lw=1.0))
    box(0.35,8.72,9.3,0.85,
        "Runnable example scripts\n"
        "Geometry, material properties and station coordinates")
    box(0.35,7.28,9.3,0.90,
        "Mesh.py + Integration.py\n"
        "Computational quadrature  →  body-fitted mapping  →  physical points and weights")
    arrow((5,8.7),(5,8.25))
    box(0.35,5.14,3.3,1.30,
        "Gravity.py\nGrav3DFwdInCCS\nDensity-weighted volume sums", "#f8efe4")
    box(4.3,5.14,5.35,1.30,
        "Magnetization.py (when needed)\nMag3DMagnetizationInCCS\n"
        "Susceptibility + remanence; optional self-demagnetization", "#eaf2ee")
    arrow((2,7.25),(2,6.48)); arrow((7,7.25),(7,6.48))
    box(4.3,3.28,5.35,1.10,
        "Magnetic.py: Mag3DFwdInCCS\n"
        "Prescribed or solved magnetization  →  volume sums\nExact total field conversion", "#eaf2ee")
    arrow((7,5.10),(7,4.42))
    box(0.35,3.28,3.3,1.10,
        "Gravity outputs\nPotential, vector and tensor", "#f8efe4")
    arrow((2,5.10),(2,4.42))
    box(0.35,1.57,9.3,1.00,
        "FileIO.py + Plot.py\n"
        "TXT models and results; example plots")
    arrow((2,3.24),(2,2.61)); arrow((7,3.24),(7,2.61))
    box(0.35,0.18,9.3,0.88,
        "RunTests.py: verify calculations\nPlotPaperFigures.py: reproduce figures and Table 1")
    fig.savefig(outputDir / "fig02_software_workflow.png", dpi=320)
    fig.savefig(outputDir / "fig02_software_workflow.pdf",
                metadata={"Author":"", "Creator":"", "Producer":""})
    figureRecord.append("fig02_software_workflow")
    plt.close(fig)


def PlotIntegrationControls():
    p = LoadRecords(dataDir / "GravityPolyhedraStatistics.txt")
    n = LoadRecords(dataDir / "GravityNearFieldStatistics.txt")
    c = LoadRecords(dataDir / "GravityCurvedStatistics.txt")
    fig, axes = plt.subplots(2, 2, figsize=(7, 5.4), layout="constrained")
    for name, color in (("irregular_convex", C2), ("concave", C1)):
        rr = [
            r for r in p["integration"] if r["shape"] == name and r["refinement"] == 0
        ]
        axes[0, 0].semilogy(
            [r["order"] for r in rr],
            [RelativeError(r, "gradient_E") for r in rr],
            "o-",
            color=color,
            label=name.replace("irregular_", ""),
        )
    axes[0, 0].set(xlabel="Gauss points per axis", ylabel="Gravity gradient error (%)")
    axes[0, 0].legend(fontsize=7)
    for q, color in ((4, C3), (8, C1), (18, C2)):
        r = next(x for x in n["fixed_order"] if x["order"] == q)
        axes[0, 1].loglog(
            n["distances_m"],
            r["max_tensor_error_by_distance_E"],
            "o-",
            color=color,
            ms=3,
            label=f"q={q}",
        )
    near = LoadRecords(dataDir / "AdaptiveGravityStatistics.txt")
    axes[0, 1].plot(
        [2],
        [near["errors"]["gradient_E"]["max_absolute"]],
        "k*",
        label="adaptive",
        ms=7,
    )
    axes[0, 1].axhline(0.002, color="gray", ls=":")
    axes[0, 1].set(xlabel="Face distance (m)", ylabel="Maximum component error (E)")
    axes[0, 1].legend(fontsize=7, ncol=2)
    axes[0, 1].set_xticks([2, 10, 30, 80], ["2", "10", "30", "80"])
    axes[0, 1].xaxis.set_minor_formatter(NullFormatter())
    for q, color in ((3, C1), (5, C3), (7, C2)):
        rr = [r for r in c["controls"] if not r["rejected"] and r["order"] == q]
        axes[1, 0].loglog(
            [r["quality"]["max_sampled_jacobian_condition"] for r in rr],
            [
                100 * r["integration_difference"]["gradient_E"]["relative_l2"]
                for r in rr
            ],
            "o",
            ms=4,
            color=color,
            label=f"q={q}",
        )
    axes[1, 0].set(
        xlabel="Maximum sampled Jacobian condition",
        ylabel="Fixed-boundary integration error (%)",
    )
    axes[1, 0].legend(fontsize=7, ncol=3)
    axes[1, 0].set_ylim(bottom=1e-4, top=1.0)
    for q, color in ((2, C1), (4, C3), (6, C2)):
        rr = [r for r in p["distortion"] if not r["rejected"] and r["order"] == q]
        axes[1, 1].semilogy(
            [r["amplitude"] for r in rr],
            [RelativeError(r, "gradient_E") for r in rr],
            "o-",
            ms=3,
            color=color,
            label=f"q={q}",
        )
    axes[1, 1].set(
        xlabel="Interior displacement / edge scale", ylabel="Gravity gradient error (%)"
    )
    axes[1, 1].legend(fontsize=7, ncol=3)
    for ax in axes.flat:
        ax.grid(alpha=0.2)
    SaveFigure(fig, "fig07_integration_controls", axes)


def PlotMagneticConvergence():
    e = LoadRecords(dataDir / "MagneticEllipsoidStatistics.txt")
    fig = plt.figure(figsize=(7, 5.1), layout="constrained")
    layout = fig.add_gridspec(2, 6)
    axes = np.array([fig.add_subplot(layout[0, 0:2]),
                     fig.add_subplot(layout[0, 2:4]),
                     fig.add_subplot(layout[0, 4:6]),
                     fig.add_subplot(layout[1, 0:3]),
                     fig.add_subplot(layout[1, 3:6])])
    for i, key in enumerate(("potential_A", "field_nT", "gradient_nT_m")):
        ax = axes.flat[i]
        for degree, color in ((1, C1), (2, C2)):
            rr = [r for r in e["rows"] if r["degree"] == degree]
            ax.loglog(
                [r["cells"] for r in rr],
                [RelativeError(r, key) for r in rr],
                "o-",
                ms=4,
                color=color,
                label=f"Q{degree}, solved M",
            )
            ax.loglog(
                [r["cells"] for r in rr],
                [r["prescribed_M_errors"][key]["relative_l2"] * 100 for r in rr],
                "s--",
                ms=3,
                color=color,
                label=f"Q{degree}, analytic M",
            )
        ax.set(
            xlabel="Cells",
            ylabel="Relative error (%)",
            title=("Magnetic potential", "Magnetic field", "Magnetic gradient")[i],
        )
        ax.grid(alpha=0.2)
        ax.set_xticks([32, 256, 864], ["32", "256", "864"])
        ax.xaxis.set_minor_formatter(NullFormatter())
    axes[0].legend(fontsize=6.5)
    ax = axes[3]
    for degree, color in ((1, C1), (2, C2)):
        rr = [r for r in e["rows"] if r["degree"] == degree]
        ax.loglog(
            [r["cells"] for r in rr],
            [100 * r["M_volume_rms_relative"] for r in rr],
            "o-",
            ms=4,
            color=color,
            label=f"Q{degree}, volume RMS",
        )
        ax.loglog(
            [r["cells"] for r in rr],
            [100 * r["mean_M_relative"] for r in rr],
            "s--",
            ms=3,
            color=color,
            label=f"Q{degree}, mean",
        )
    ax.set(xlabel="Cells", ylabel="Magnetization error (%)")
    ax.grid(alpha=0.2)
    ax.legend(fontsize=6.5, loc="lower left", bbox_to_anchor=(0.02, 0.12))
    ax.set_xticks([32, 256, 864], ["32", "256", "864"])
    ax.xaxis.set_minor_formatter(NullFormatter())
    z = LoadArrays(dataDir / "MagneticEllipsoid.txt")
    change = np.linalg.norm(z["finest_M"] - z["reference_M"], axis=1)
    ax = axes[4]
    im = ax.scatter(z["finest_centres"][:, 0], z["finest_centres"][:, 2],
                    c=change, s=5, cmap="magma")
    AlignedColorbar(fig, ax, im, r"$|\mathbf{M}-\mathbf{M}_{\mathrm{ref}}|$ (A m$^{-1}$)")
    ax.set(xlabel="x (m)", ylabel="z (m)")
    ax.invert_yaxis()
    SaveFigure(fig, "fig09_magnetic_convergence", axes)


def PlotMagneticPolyConvergence():
    r = LoadRecords(dataDir / "MagneticPolyhedraStatistics.txt")["rows"]
    fig, axes = plt.subplots(1, 3, figsize=(7, 2.7), layout="constrained")
    for i, key in enumerate(("potential_A", "field_nT", "gradient_nT_m")):
        for shape, color in (("convex", C2), ("concave", C1)):
            rr = [x for x in r if x["shape"] == shape]
            axes[i].semilogy(
                [x["order"] for x in rr],
                [RelativeError(x, key) for x in rr],
                "o-",
                ms=3,
                color=color,
                label=shape,
            )
        axes[i].set(
            xlabel="Gauss points per axis",
            ylabel="Relative error (%)",
            title=("Magnetic potential", "Magnetic field", "Magnetic gradient")[i],
        )
        axes[i].grid(alpha=0.2)
    axes[0].legend(fontsize=7)
    SaveFigure(fig, "fig11_magnetic_poly_convergence", axes)


def PlotPerformance():
    b = LoadRecords(dataDir / "PerformanceStatistics.txt")
    fig, axes = plt.subplots(2, 2, figsize=(7, 5.5), layout="constrained")
    for method, color in (("bodyfit", C2), ("voxel", C1)):
        rr = [
            r
            for r in b["rows"]
            if r["group"] == "terrain"
            and r["method"] == method
            and (method == "bodyfit" or r["fractions"] == 4)
        ]
        for i, y in enumerate(("total_setup_plus_median_seconds", "peak_rss_mb")):
            axes[0, i].loglog(
                [RelativeError(r, "gradient_E") for r in rr],
                [r[y] for r in rr],
                "o-",
                ms=4,
                color=color,
                label="Fitted" if method == "bodyfit" else "Prisms",
            )
        for r in rr:
            lab = f"q={r['order']}" if method == "bodyfit" else f"n={r['n']}"
            offset = (-25, 5) if method == "voxel" and r["n"] == 12 else (3, 4)
            axes[0, 0].annotate(
                lab,
                (RelativeError(r, "gradient_E"), r["total_setup_plus_median_seconds"]),
                fontsize=6,
                xytext=offset,
                textcoords="offset points",
            )
    axes[0, 0].set(
        xlabel="Gravity gradient error (%)", ylabel="Setup + median evaluation (s)"
    )
    axes[0, 0].margins(y=0.1)
    axes[0, 1].set(
        xlabel="Gravity gradient error (%)", ylabel="Whole-process peak RSS (MB)"
    )
    for physics, color in (("gravity", C2), ("magnetic", C1)):
        rr = [
            r
            for r in b["rows"]
            if r["group"] == "external"
            and r["physics"] == physics
            and r["nobs_axis"] == 7
        ]
        axes[1, 0].loglog(
            [r["cells"] for r in rr],
            [r["median_seconds"] for r in rr],
            "o-",
            ms=4,
            color=color,
            label=physics,
        )
    axes[1, 0].set(
        xlabel="Q2 cells (49 stations)", ylabel="External evaluation median (s)"
    )
    axes[1, 0].set_ylim(bottom=0.01)
    rr = [r for r in b["rows"] if r["group"] == "demag"]
    ax = axes[1, 1]
    ax.loglog(
        [r["cells"] for r in rr],
        [r["median_seconds"] for r in rr],
        "o-",
        color=C2,
        ms=4,
        label="assembly + solve",
    )
    ax.set(xlabel="Q2 magnetic cells", ylabel="Median time (s)")
    ax2 = ax.twinx()
    ax2.loglog(
        [r["cells"] for r in rr],
        [r["operator_mb"] for r in rr],
        "s--",
        color=C1,
        ms=4,
        label="dense D",
    )
    ax2.set_ylabel("D storage (MB)", color=C1)
    ax.set_xticks([32, 81, 256], ["32", "81", "256"])
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_yticks([2, 5, 10, 30], ["2", "5", "10", "30"])
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_ylim(1, 50)
    ax2.set_ylim(0.02, 10)
    for ax in axes.flat:
        ax.grid(alpha=0.2)
        ax.legend(fontsize=7, loc="best")
    handles, legendLabels = axes[1, 1].get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    axes[1, 1].legend(handles + h2, legendLabels + l2, fontsize=7, loc="upper left")
    SaveFigure(fig, "fig20_cost", axes)


def AlignedColorbar(fig, ax, mappable, unit):
    """Attach a colorbar whose height follows the actual parent axes box."""
    cax = ax.inset_axes(
        [1.18 if hasattr(ax, "zaxis") else 1.055, 0, 0.045, 1], transform=ax.transAxes
    )
    cb = fig.colorbar(mappable, cax=cax)
    cb.set_label(unit, labelpad=2, fontsize=7)
    cb.ax.tick_params(labelsize=6)
    fmt = ScalarFormatter(useMathText=True)
    fmt.set_powerlimits((-2, 3))
    cb.formatter = fmt
    cb.locator = MaxNLocator(5)
    cb.update_ticks()
    cb.ax.yaxis.get_offset_text().set_fontsize(6)
    ax._bodyfit_colorbar_axes = cax
    return cb


def SaveFigure(fig, name, axes):
    """Write the result record in the module output directory."""
    removedTitles = []
    for ax in fig.axes:
        if ax.get_title():
            removedTitles.append(ax.get_title())
        ax.set_title("")
        ax.set_facecolor("white")
        if hasattr(ax, "zaxis"):
            ax.grid(False)
            for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
                axis.set_pane_color((1, 1, 1, 0))
                axis.pane.set_edgecolor((1, 1, 1, 0))
            if ax._axis3don:
                # All 12 box edges; only the three native axes carry ticks.
                bounds = np.array([ax.get_xbound(), ax.get_ybound(), ax.get_zbound()])
                edges = []
                for direction in range(3):
                    others = [k for k in range(3) if k != direction]
                    for sides in itertools.product((0, 1), repeat=2):
                        edge = np.zeros((2, 3))
                        edge[:, direction] = bounds[direction]
                        for k, side in zip(others, sides):
                            edge[:, k] = bounds[k, side]
                        edges.append(edge)
                for edge in edges:
                    ax.add_collection3d(Line3DCollection([edge], colors="#909090",
                                                        linewidths=0.45), autolim=False)
        else:
            for spine in ax.spines.values():
                spine.set_visible(True)
                spine.set_linewidth(0.65)
        if name == "fig01_mapping" and not hasattr(ax, "zaxis"):
            for spine in ax.spines.values():
                spine.set_visible(False)
    for ch, ax in zip("abcdefghijklmnopqrstuvwxyz", np.ravel(axes)):
        kw = dict(
            fontsize=9,
            fontweight="bold",
            bbox=dict(facecolor="white", alpha=1, edgecolor="none", pad=1),
            zorder=30,
        )
        if hasattr(ax, "text2D"):
            yLabel = 0.29 if name == "fig03_benchmark_models" and ch == "f" else 0.06
            ax.text2D(0.02, yLabel, "(" + ch + ")", transform=ax.transAxes, **kw)
        else:
            yLabel = (
                0.1
                if ch == "d"
                and name in ("fig07_integration_controls", "fig18_exact_total_field")
                else 0.035
            )
            if name == "fig01_mapping" and ch in ("a", "b"):
                yLabel = 0.13
            ax.text(0.025, yLabel, "(" + ch + ")", transform=ax.transAxes, **kw)
    fig.canvas.draw()
    colorbarErrors = []
    for ax in fig.axes:
        if hasattr(ax, "_bodyfit_colorbar_axes"):
            cbax = ax._bodyfit_colorbar_axes
            colorbarErrors.append(
                abs(ax.get_window_extent().height - cbax.get_window_extent().height)
            )
    if max(colorbarErrors, default=0) > 1e-6:
        raise RuntimeError(f"{name}: mismatched colorbar height")
    styleRecord.append(
        dict(
            figure=name,
            subplot_titles_removed=removedTitles,
            colorbar_height_error_pixels=colorbarErrors,
            titles_remaining=[ax.get_title() for ax in fig.axes if ax.get_title()],
        )
    )
    fig.savefig(outputDir / (name + ".png"), dpi=320)
    fig.savefig(
        outputDir / (name + ".pdf"), dpi=320,
        metadata={"Author": "", "Creator": "", "Producer": ""},
    )
    figureRecord.append(name)
    plt.close(fig)


def SpatialAxes(ax, title, limits=None):
    ax.set_title(title, fontsize=9, pad=2)
    ax.set(xlabel="x (m)", ylabel="y (m)")
    ax.set_zlabel("z (m)")
    if limits is not None:
        ax.set(xlim=limits[0], ylim=limits[1], zlim=limits[2])
    else:
        ax.invert_zaxis()
    ax.set_box_aspect((1, 1, 0.8), zoom=0.86)
    ax.view_init(25, -55)
    ax.tick_params(pad=0, labelsize=6)
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.set_major_locator(MaxNLocator(3))
        axis.label.set_size(7)
        axis.labelpad = 0


def HexSurface(ax, cells, color="#e8bc79", alpha=1.0):
    degree = 1 if cells.shape[1] == 8 else 2
    reference = SIGNS if degree == 1 else Q2_POINTS
    faces = {}
    for cell in cells:
        for axis in range(3):
            for sign in (-1, 1):
                idx = np.flatnonzero(reference[:, axis] == sign)
                key = tuple(sorted(map(tuple, np.round(cell[idx], 7))))
                if key in faces:
                    del faces[key]
                else:
                    faces[key] = (cell, axis, sign)
    patches = []
    edges = []
    u = np.linspace(-1, 1, 5)
    uv = np.array(list(itertools.product(u, u)))
    for cell, axis, sign in faces.values():
        others = [i for i in range(3) if i != axis]
        p = np.zeros((25, 3))
        p[:, axis] = sign
        p[:, others] = uv
        q = (MappedBasis(p, degree)[0] @ cell).reshape(5, 5, 3)
        for i in range(4):
            for j in range(4):
                patches.append(q[[i, i + 1, i + 1, i], [j, j, j + 1, j + 1]])
        edges.extend([q[0], q[-1], q[:, 0], q[:, -1]])
    ax.add_collection3d(
        Poly3DCollection(patches, facecolor=color, edgecolor="none", alpha=alpha)
    )
    ax.add_collection3d(
        Line3DCollection(edges, colors="#765b37", linewidths=0.32, alpha=alpha)
    )
    ax.auto_scale_xyz(*cells.reshape(-1, 3).T)


def PlotMapping():
    fig = plt.figure(figsize=(7, 4.0), layout="constrained")
    fig.get_layout_engine().set(rect=(0, 0.065, 1, 0.935))
    a = fig.add_subplot(221)
    b = fig.add_subplot(222)
    x = np.linspace(-1, 1, 201)

    def mapped(x, t):
        return (
            0.18 * np.sin(3 * x)
            + t * (1 - 0.18 * np.sin(3 * x))
            + 0.14 * np.sin(np.pi * t) * np.cos(2 * x)
        )

    for t in np.linspace(0, 1, 7):
        a.plot(x, mapped(x, t), color=C2, lw=0.8)
    for xx in np.linspace(-1, 1, 9):
        t = np.linspace(0, 1, 101)
        a.plot(np.full_like(t, xx), mapped(xx, t), color=C2, lw=0.8)
    a.plot(x, mapped(x, 0), color=C1, lw=2, label="Terrain")
    a.plot(x, mapped(x, 0.5), color=C3, lw=2, label="Geological interface")
    a.set(
        xlim=(-1.05, 1.05),
        ylim=(1.1, -0.3),
        xlabel="Physical space",
        ylabel="",
        title="Physical mesh: schematic section",
    )
    a.set_xticks([])
    a.set_yticks([])
    # A figure-level legend keeps both boundary labels outside the mesh section.
    handles, boundaryLabels = a.get_legend_handles_labels()
    fig.legend(
        handles,
        boundaryLabels,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.0),
        ncol=2,
        frameon=False,
        fontsize=7,
    )
    for t in np.linspace(0, 1, 7):
        b.plot([-1, 1], [t, t], color=C2, lw=0.8)
    for xx in np.linspace(-1, 1, 9):
        b.plot([xx, xx], [0, 1], color=C2, lw=0.8)
    b.plot([-1, 1], [0, 0], color=C1, lw=2)
    b.plot([-1, 1], [0.5, 0.5], color=C3, lw=2)
    b.set(
        xlim=(-1.05, 1.05),
        ylim=(1.1, -0.3),
        xlabel="Computational space",
        ylabel="",
        title="Logical block: interfaces aligned",
    )
    b.set_xticks([])
    b.set_yticks([])
    c = fig.add_subplot(223, projection="3d")
    d = fig.add_subplot(224, projection="3d")
    cells = LoadArrays(dataDir / "GravityCurved.txt")["tilted_ellipsoid_p2_cells"]
    cell = cells[np.argmax(MappedCentres(cells)[:, 0])]
    q = np.array(list(itertools.product((-1 / np.sqrt(3), 1 / np.sqrt(3)), repeat=3)))
    for ax, nodes, isphysical in ((c, cell, True), (d, Q2_POINTS, False)):
        for axis in range(3):
            for signs in itertools.product((-1, 1), repeat=2):
                p = np.zeros((31, 3))
                p[:, axis] = np.linspace(-1, 1, 31)
                p[:, [i for i in range(3) if i != axis]] = signs
                edge = MappedBasis(p, 2)[0] @ nodes
                ax.plot(*edge.T, color=C2, lw=1)
        ax.scatter(*nodes.T, s=9, color=C2, alpha=0.75)
        g = MappedBasis(q, 2)[0] @ nodes
        ax.scatter(*g.T, s=18, color=C1, marker="x")
        ax.set_box_aspect((1, 1, 0.75))
        ax.view_init(24, -55)
        ax.tick_params(labelsize=6, pad=0)
        ax.set_title(
            "Mapped Q2 cell (meters)" if isphysical else "Reference cube: 27 nodes",
            fontsize=9,
            pad=0,
        )
        for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
            axis.set_major_locator(MaxNLocator(3))
        if isphysical:
            ax.invert_zaxis()
            ax.set(xlabel="x", ylabel="y", zlabel="")

            ax.xaxis.labelpad = 0
            ax.yaxis.labelpad = 0
            ax.zaxis.labelpad = 0
        else:
            ax.set(xlabel=r"$\xi$", ylabel=r"$\eta$", zlabel=r"$\zeta$")
    for schematicAxis in (c, d):
        schematicAxis.set_axis_off()
    fig.add_artist(
        FancyArrowPatch(
            (0.44, 0.31),
            (0.57, 0.31),
            arrowstyle="<-",
            mutation_scale=14,
            transform=fig.transFigure,
            color="#333",
            lw=1.2,
        )
    )
    fig.text(0.505, 0.335, r"$\mathbf{y}_c(\xi,\eta,\zeta)$", ha="center", fontsize=9)
    for ax in (a, b, c, d):
        ax.set_axis_off()
        if hasattr(ax, "zaxis"):
            for txt in list(ax.texts):
                txt.remove()
    SaveFigure(fig, "fig01_mapping", [a, b, c, d])


def PlotModels():
    z = LoadArrays(dataDir / "GravityCurved.txt")
    p = LoadArrays(dataDir / "GravityPolyhedra.txt")
    fig = plt.figure(figsize=(7, 4.9))
    # Leave room beside each 3D frame for its native z-axis label.
    fig.subplots_adjust(left=0.01, right=0.91, bottom=0.03, top=0.98,
                        wspace=0.22, hspace=0.12)
    axes = []
    entries = [
        ("Sphere Q1", "sphere_p1_cells"),
        ("Sphere Q2", "sphere_p2_cells"),
        ("Ellipsoid Q1", "tilted_ellipsoid_p1_cells"),
        ("Ellipsoid Q2", "tilted_ellipsoid_p2_cells"),
    ]
    for i, (title, key) in enumerate(entries):
        ax = fig.add_subplot(2, 3, i + 1, projection="3d")
        axes.append(ax)
        HexSurface(ax, z[key])
        SpatialAxes(ax, title + " (256 cells)")
    for i, (name, title) in enumerate(
        (("irregular_convex", "Convex (64 cells)"), ("concave", "Concave (80 cells)"))
    ):
        ax = fig.add_subplot(2, 3, i + 5, projection="3d")
        axes.append(ax)
        HexSurface(ax, p[name + "_cells"])
        SpatialAxes(ax, title)
        if i:
            ax.view_init(28, 65)
            ax.zaxis.set_ticks_position("upper")
            ax.zaxis.set_label_position("upper")
    SaveFigure(fig, "fig03_benchmark_models", axes)


def PlotProfile(shape, name, magnetic=False, poly=False):
    z = LoadArrays(dataDir / "ResponseProfiles.txt")
    x = z["observations"][:, 0]
    keys = (
        ("potential_A", "field_nT", "gradient_nT_m")
        if magnetic
        else ("potential_m2_s2", "gravity_mGal", "gradient_E")
    )
    titles = (
        (r"$\phi$ (A)", r"$B_z$ (nT)", r"$C_{zz}$ (nT m$^{-1}$)")
        if magnetic
        else (r"$U$ (m$^2$ s$^{-2}$)", r"$g_z$ (mGal)", r"$T_{zz}$ (E)")
    )
    units = ("A", "nT", "nT m$^{-1}$") if magnetic else (r"m$^2$ s$^{-2}$", "mGal", "E")
    fig, axes = plt.subplots(2, 3, figsize=(7, 4.4), layout="constrained")
    for j, key in enumerate(keys):
        take = lambda a: a if a.ndim == 1 else (a[:, 2] if a.ndim == 2 else a[:, 2, 2])
        if poly:
            for body, color in (("convex", C2), ("concave", C1)):
                pre = body + ("_magnetic" if magnetic else "_gravity")
                ref = take(z[pre + "_reference_" + key])
                val = take(z[pre + "_q4_" + key])
                axes[0, j].plot(x, ref, color=color, lw=1.4, label=body + " reference")
                axes[0, j].plot(
                    x[::6],
                    val[::6],
                    "o",
                    ms=2.6,
                    mfc="none",
                    mec=color,
                    label=body + " q=4",
                )
                axes[1, j].plot(x, val - ref, color=color, label=body)
        else:
            ref = take(z[shape + "_reference_" + key])
            axes[0, j].plot(x, ref, "k-", lw=1.5, label="Reference")
            alternatives = (
                (("computed", "Q2, solved M", C2),)
                if magnetic
                else (("p1", "Q1", C1), ("p2", "Q2", C2))
            )
            for prefix, label, color in alternatives:
                val = take(z[shape + "_" + prefix + "_" + key])
                axes[0, j].plot(
                    x[::5],
                    val[::5],
                    ("o" if prefix != "p1" else "s"),
                    ms=3,
                    mfc="none",
                    mec=color,
                    label=label,
                )
                axes[1, j].plot(x, val - ref, color=color, label=label)
            if not magnetic:
                # The same vertical axis would hide Q2; explicitly labeled second axis.
                ax2 = axes[1, j].twinx()
                q2 = take(z[shape + "_p2_" + key]) - ref
                axes[1, j].lines[-1].remove()
                ax2.plot(x, q2, color=C2)
                ax2.tick_params(axis="y", labelsize=6, labelcolor=C2)
                ax2.set_ylabel("Q2 residual (" + units[j] + ")", color=C2, fontsize=7)
                ax2.ticklabel_format(
                    axis="y", style="sci", scilimits=(0, 0), useMathText=True
                )
                axes[1, j].set_ylabel("Q1 residual (" + units[j] + ")", color=C1)
        axes[0, j].set_ylabel(titles[j])
        axes[1, j].axhline(0, color=".7", lw=0.6)
        if magnetic or poly:
            axes[1, j].set_ylabel("Residual (" + units[j] + ")")
        for i in (0, 1):
            axes[i, j].set_xlabel("x (m)")
            axes[i, j].grid(alpha=0.18)
            axes[i, j].ticklabel_format(
                axis="y", style="sci", scilimits=(-2, 3), useMathText=True
            )
        if j == 0:
            axes[0, j].legend(fontsize=6, loc="best")
    SaveFigure(fig, name, axes)


def MapPanel(fig, ax, obs, v, title, unit, limit=None, sequential=False):
    n = int(round(np.sqrt(len(obs))))
    assert n * n == len(obs)
    if sequential:
        lo, hi = (float(v.min()), float(v.max())) if limit is None else limit
        cmap = "viridis"
    else:
        limit = max(np.max(abs(v)), 1e-30) if limit is None else limit
        lo, hi = -limit, limit
        cmap = "RdBu_r"
    im = ax.contourf(
        obs[:, 0].reshape(n, n),
        obs[:, 1].reshape(n, n),
        v.reshape(n, n),
        levels=np.linspace(lo, hi, 33),
        cmap=cmap,
        vmin=lo,
        vmax=hi,
    )
    AlignedColorbar(fig, ax, im, unit)
    ax.set(
        xlabel="x (m)",
        ylabel="y (m)" if ax.get_subplotspec().is_first_col() else "",
        aspect="equal",
    )
    ax.tick_params(labelsize=6)
    ax.xaxis.set_major_locator(MaxNLocator(3))
    ax.yaxis.set_major_locator(MaxNLocator(3))
    return im


def PlotTerrainGeometry():
    g = LoadArrays(dataDir / "GravityTerrain.txt")
    m = LoadArrays(dataDir / "MagneticTerrain.txt")
    fig = plt.figure(figsize=(7, 4.9), layout="constrained")
    axes = []
    ax = fig.add_subplot(221, projection="3d")
    axes.append(ax)
    top = np.c_[g["xy"], g["horizons"][0]]
    ax.add_collection3d(
        Poly3DCollection(
            top[g["triangles"]],
            facecolor="#7dbec9",
            edgecolor="#257286",
            linewidth=0.3,
            alpha=0.35,
        )
    )
    HexSurface(ax, g["cells"][g["region"] == 2])
    ax.scatter(*g["observations"].T, s=3, color="k")
    SpatialAxes(
        ax,
        "Gravity: terrain, lens and stations",
        ((-380, 380), (-380, 380), (390, -120)),
    )
    ax = fig.add_subplot(222, projection="3d")
    axes.append(ax)
    nodes = m["nodes"]
    top = nodes[0]
    faces = [
        top[[i, i + 1, i + 1, i], [j, j, j + 1, j + 1]]
        for i in range(8)
        for j in range(8)
    ]
    ax.add_collection3d(
        Poly3DCollection(
            faces, facecolor="#7dbec9", edgecolor="#257286", linewidth=0.3, alpha=0.3
        )
    )
    # Region numbering is 0=overburden, 1=host, 2=lens, 3=basement.
    HexSurface(ax, m["cells"][m["region"] == 2])
    ax.scatter(*m["observations_m"][::8].T, s=1.6, color="k")
    SpatialAxes(
        ax,
        "Magnetic: distinct fitted construction",
        ((-420, 420), (-420, 420), (450, -130)),
    )
    ax = fig.add_subplot(223)
    axes.append(ax)
    # Actual planar model section; evaluate region properties on a dense display grid.
    from tests.Models import TerrainModel

    model = TerrainModel()
    x = np.linspace(-360, 360, 401)
    z = np.linspace(-90, 365, 301)
    xx, zz = np.meshgrid(x, z)
    v = model.PropertyAt(np.c_[xx.ravel(), np.zeros(xx.size), zz.ravel()]).reshape(
        xx.shape
    )
    im = ax.pcolormesh(x, z, v, cmap="viridis", vmin=-120, vmax=1600,
                       shading="nearest", rasterized=True)
    AlignedColorbar(fig, ax, im, "Density contrast (kg m$^{-3}$)")
    ax.set(
        xlabel="x (m)",
        ylabel="z (m)",
        ylim=(365, -90),
        title="Gravity material section",
    )
    ax = fig.add_subplot(224)
    axes.append(ax)
    # A true logical mesh sheet; lateral warp means physical y is not identically zero.
    sheet = nodes[:, 4, :, :]
    colors = ["#86c5cc"] * 3 + ["#e8ac56"] * 2 + ["#ddd"] * 3
    for k in range(8):
        for i in range(8):
            points = sheet[[k, k, k + 1, k + 1], [i, i + 1, i + 1, i]][:, [0, 2]]
            ax.fill(
                points[:, 0],
                points[:, 1],
                facecolor=colors[k],
                edgecolor="#555",
                lw=0.45,
            )
    ax.set(
        xlabel="x (m)",
        ylabel="z (m)",
        ylim=(440, -110),
        title="Magnetic mesh: shared interfaces",
    )
    SaveFigure(fig, "fig12_dual_geometry", axes)


def PlotGravityTerrain(errors=False):
    z = LoadArrays(dataDir / "GravityTerrainMaps.txt")
    obs = z["observations"]
    fig, axes = plt.subplots(2, 3, figsize=(7, 4.9), layout="constrained")
    for j, (key, title, unit) in enumerate(
        (
            ("potential_m2_s2", "U", "m$^2$ s$^{-2}$"),
            ("gravity_mGal", "gz", "mGal"),
            ("gradient_E", "Tzz", "E"),
        )
    ):
        take = lambda a: a if a.ndim == 1 else (a[:, 2] if a.ndim == 2 else a[:, 2, 2])
        ref = take(z["reference_" + key])
        got = take(z["bodyfit_q11_" + key])
        if errors:
            MapPanel(fig, axes[0, j], obs, got - ref, "Fitted residual: " + title, unit)
            MapPanel(
                fig,
                axes[1, j],
                obs,
                take(z["voxel_n36_f4_" + key]) - ref,
                "Prism residual: " + title,
                unit,
            )
        else:
            lim = max(np.max(np.abs(ref)), np.max(np.abs(got)))
            MapPanel(
                fig,
                axes[0, j],
                obs,
                ref,
                "Reference: " + title,
                unit,
                lim,
            )
            MapPanel(
                fig,
                axes[1, j],
                obs,
                got,
                "Fitted: " + title,
                unit,
                lim,
            )
    SaveFigure(
        fig, "fig14_terrain_errors" if errors else "fig13_terrain_responses", axes
    )


def PlotMagneticScenarios():
    z = LoadArrays(dataDir / "MagneticTerrain.txt")
    obs = z["observations_m"]
    fig, axes = plt.subplots(3, 3, figsize=(7, 6.0), layout="constrained")
    lim = max(np.max(abs(z[c + "_exact_nT"])) for c in CASES)
    for i, (case, title) in enumerate(zip(CASES, CASE_NAMES)):
        MapPanel(fig, axes.flat[i], obs, z[case + "_exact_nT"], title, "nT", lim)
    MapPanel(
        fig,
        axes.flat[7],
        obs,
        z["strong_self_demag_exact_nT"] - z["strong_no_demag_exact_nT"],
        "Strong demagnetization\nchange",
        "nT",
    )
    MapPanel(
        fig,
        axes.flat[8],
        obs,
        z["combined_exact_nT"] - z["anisotropic_self_demag_exact_nT"],
        "Coupled remanence\nchange",
        "nT",
    )
    SaveFigure(fig, "fig15_magnetic_scenarios", axes)


def PlotMagneticComponents(tensor=False):
    z = LoadArrays(dataDir / "MagneticTerrain.txt")
    obs = z["observations_m"]
    if tensor:
        items = [
            (z["combined_gradient_nT_m"][:, i, j], f"C{a}{b}", "nT m$^{-1}$")
            for i, j, a, b in (
                (0, 0, "x", "x"),
                (0, 1, "x", "y"),
                (0, 2, "x", "z"),
                (1, 1, "y", "y"),
                (1, 2, "y", "z"),
                (2, 2, "z", "z"),
            )
        ]
        fig, axes = plt.subplots(2, 3, figsize=(7, 4.8), layout="constrained")
    else:
        items = [(z["combined_potential_A"], "Magnetic potential", "A")] + [
            (z["combined_field_nT"][:, i], "B" + a, "nT") for i, a in enumerate("xyz")
        ]
        fig, axes = plt.subplots(2, 2, figsize=(7, 5.1), layout="constrained")
    for ax, (v, title, unit) in zip(axes.flat, items):
        MapPanel(fig, ax, obs, v, title, unit)
    SaveFigure(
        fig, "fig17_magnetic_gradient" if tensor else "fig16_magnetic_components", axes
    )


def PlotExactTotalField():
    z = LoadArrays(dataDir / "MagneticTerrain.txt")
    obs = z["observations_m"]
    fig, axes = plt.subplots(2, 2, figsize=(7, 5.2), layout="constrained")
    lim = max(abs(z["combined_exact_nT"]))
    MapPanel(
        fig,
        axes[0, 0],
        obs,
        z["combined_exact_nT"],
        "Exact total-field anomaly",
        "nT",
        lim,
    )
    MapPanel(
        fig,
        axes[0, 1],
        obs,
        z["combined_linear_nT"],
        "Projected total-field anomaly",
        "nT",
        lim,
    )
    MapPanel(
        fig,
        axes[1, 0],
        obs,
        z["combined_projection_error_nT"],
        "Exact − projected",
        "nT",
    )
    theta = np.linspace(0, np.pi, 361)
    ax = axes[1, 1]
    for r, color in ((0.01, C2), (0.1, C3), (0.5, C1)):
        # Algebraic error of the projection, normalized by anomaly magnitude.
        e = (
            (np.sqrt(1 + 2 * r * np.cos(theta) + r * r) - 1 - r * np.cos(theta))
            / r
            * 100
        )
        ax.plot(theta * 180 / np.pi, e, color=color,
                label=rf"$|\mathbf{{B}}_a|/|\mathbf{{B}}_0| = {r}$")
    ax.set(
        xlabel=r"Angle between $\mathbf{B}_0$ and $\mathbf{B}_a$ (degrees)",
        ylabel=r"Projection error / $|\mathbf{B}_a|$ (%)",
        title="Directional dependence of approximation",
    )
    ax.legend(fontsize=7)
    ax.grid(alpha=0.2)
    SaveFigure(fig, "fig18_exact_total_field", axes)


def PlotMagnetization():
    z = LoadArrays(dataDir / "MagneticTerrain.txt")
    centres = MappedCentres(z["cells"])
    lens = z["region"] == 2
    e = LoadArrays(dataDir / "MagneticEllipsoid.txt")
    fig = plt.figure(figsize=(7, 5.2), layout="constrained")
    layout = fig.add_gridspec(2, 2, height_ratios=(1.3, 1))
    axes = []
    lim = max(
        np.linalg.norm(z[c + "_M_A_m"][lens], axis=1).max()
        for c in ("anisotropic_self_demag", "combined")
    )
    norm = Normalize(0, lim)
    for i, case in enumerate(("anisotropic_self_demag", "combined")):
        ax = fig.add_subplot(layout[0, i], projection="3d")
        axes.append(ax)
        m = z[case + "_M_A_m"][lens]
        xyz = centres[lens]
        mag = np.linalg.norm(m, axis=1)
        col = plt.cm.viridis(norm(mag))
        ax.quiver(
            *xyz.T,
            *(m / mag[:, None]).T,
            length=32,
            normalize=False,
            colors=col,
            linewidth=0.7,
        )
        ax.auto_scale_xyz(*xyz.T)
        SpatialAxes(
            ax,
            "Lens M: " + ("anisotropy + demag." if i == 0 else "also with remanence"),
        )
        AlignedColorbar(fig, ax, ScalarMappable(norm=norm, cmap="viridis"), "|M| (A m$^{-1}$)")
    ax = fig.add_subplot(layout[1, :])
    axes.append(ax)
    values = [
        np.max(abs(z[a + "_exact_nT"] - z[b + "_exact_nT"]))
        for a, b in [
            ("weak_with_remanence", "weak_induced"),
            ("strong_self_demag", "strong_no_demag"),
            ("anisotropic_no_demag", "strong_no_demag"),
            ("combined", "anisotropic_self_demag"),
        ]
    ]
    bars = ax.barh(
        [r"Weak: add $M_r$", "Strong: add demag.", "Scalar → tensor", r"Coupled: add $M_r$"],
        values,
        color=[C1, C2, C3, "#6a519f"],
    )
    for bar, v in zip(bars, values):
        ax.text(
            v + 10,
            bar.get_y() + bar.get_height() / 2,
            f"{v:.0f}",
            va="center",
            fontsize=7,
        )
    ax.set(
        xlabel="Peak paired change in exact ΔT (nT)",
        xlim=(0, max(values) * 1.2),
        title="Physical changes, not numerical errors",
    )
    ax.margins(y=0.12)
    ax.invert_yaxis()
    SaveFigure(fig, "fig19_magnetization", axes)


def PlotAllGravity(errors=False):
    z = LoadArrays(dataDir / "GravityTerrainMaps.txt")
    obs = z["observations"]
    fields = {
        k: z["bodyfit_q11_" + k] - (z["reference_" + k] if errors else 0)
        for k in ("gravity_mGal", "gradient_E")
    }
    items = [
        (fields["gravity_mGal"][:, i], "g" + a, "mGal") for i, a in enumerate("xyz")
    ]
    items += [
        (fields["gradient_E"][:, i, j], f"T{a}{b}", "E")
        for i, j, a, b in (
            (0, 0, "x", "x"),
            (0, 1, "x", "y"),
            (0, 2, "x", "z"),
            (1, 1, "y", "y"),
            (1, 2, "y", "z"),
            (2, 2, "z", "z"),
        )
    ]
    fig, axes = plt.subplots(3, 3, figsize=(7, 6.5), layout="constrained")
    for ax, (v, title, unit) in zip(axes.flat, items):
        MapPanel(
            fig,
            ax,
            obs,
            v,
            ("Residual " if errors else "") + title,
            unit,
        )
    SaveFigure(
        fig,
        "figA2_gravity_component_errors" if errors else "figA1_gravity_components",
        axes,
    )


def PlotPaperFigures():
    """PLOTPAPERFIGURES draws the requested paper figures and records output names."""
    outputDir.mkdir(parents=True, exist_ok=True)
    SaveGravityConvergenceTable()
    figureRecord.clear()
    styleRecord.clear()
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8,
            "axes.titlesize": 8,
            "axes.labelsize": 8,
            "legend.fontsize": 7,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "axes.spines.top": True,
            "axes.spines.right": True,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )
    functions = {
        "01": PlotFigure01,
        "02": PlotFigure02,
        "03": PlotFigure03,
        "04": PlotFigure04,
        "05": PlotFigure05,
        "06": PlotFigure06,
        "07": PlotFigure07,
        "08": PlotFigure08,
        "09": PlotFigure09,
        "10": PlotFigure10,
        "11": PlotFigure11,
        "12": PlotFigure12,
        "13": PlotFigure13,
        "14": PlotFigure14,
        "15": PlotFigure15,
        "16": PlotFigure16,
        "17": PlotFigure17,
        "18": PlotFigure18,
        "19": PlotFigure19,
        "20": PlotFigure20,
        "A1": PlotFigureA1,
        "A2": PlotFigureA2,
    }
    if figureNumbers == "all":
        selected = list(functions)
    else:
        selected = [str(value).upper().zfill(2) for value in figureNumbers]
    unknown = [key for key in selected if key not in functions]
    if unknown:
        raise ValueError(f"PlotPaperFigures: unknown figure numbers {unknown}.")
    for number in selected:
        functions[number]()
        print(f"Generated Figure {number}.", flush=True)



if __name__ == "__main__":
    PlotPaperFigures()
