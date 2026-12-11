"""Geometry controls for the forward-accuracy campaign, not an automatic mesher.

Q1 and 27-node Q2 multi-block curved meshes, star-shaped polyhedra, and a
conforming terrain/interface model. No PDE solves and no density rescaling.

Deterministic benchmark constructors for smooth bodies, polyhedra and layered terrain. These are not a general-purpose hexahedral mesher.

Author: Tao Chen
Email: chentaosx@hotmail.com
"""

import itertools
import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.spatial import ConvexHull, Delaunay
from scipy.spatial.transform import Rotation
from bodyfitpf.Mesh import MappedBasis, MappedQuadrature, CheckMesh
from bodyfitpf.Mesh import EllipsoidMesh
from bodyfitpf.Mesh import SIGNS, FACES, Q1Basis, SplitHex, CheckQ1Mesh
from tests.References import Polyhedron, TetraBoundary

Q2_POINTS = np.array(list(itertools.product((-1.0, 0.0, 1.0), repeat=3)))


def TetraToHex(tets):
    """Partition a tetrahedron into four conforming Q1 hexahedra without changing its boundary."""
    cells = []
    for tet in np.asarray(tets):
        for i in range(4):
            v = tet[[i] + [j for j in range(4) if j != i]].copy()
            if np.linalg.det((v[1:] - v[0]).T) < 0:
                v[[1, 2]] = v[[2, 1]]
            cells.append(
                [
                    v[0],
                    (v[0] + v[1]) / 2,
                    v[[0, 1, 2]].mean(axis=0),
                    (v[0] + v[2]) / 2,
                    (v[0] + v[3]) / 2,
                    v[[0, 1, 3]].mean(axis=0),
                    v.mean(axis=0),
                    v[[0, 2, 3]].mean(axis=0),
                ]
            )
    return np.array(cells)


def StarTets(poly, point):
    """Join an interior point to the supplied oriented surface triangles."""
    point = np.asarray(point)
    tri = poly.vertices[poly.faces]
    determinant = np.einsum(
        "fi,fi->f", tri[:, 0] - point, np.cross(tri[:, 1] - point, tri[:, 2] - point)
    )
    if np.any(determinant <= 0):
        raise ValueError("Chosen point is not strictly in the visibility kernel")
    return np.concatenate([np.broadcast_to(point, (len(tri), 1, 3)), tri], axis=1)


def IrregularBody(concave=False):
    """Construct the fixed convex or concave reference body and its conforming hex decomposition."""
    rot = Rotation.from_euler("xyz", [17, -24, 31], degrees=True).as_matrix()
    centre = np.array([23.0, -18.0, 200.0])
    if not concave:
        v = np.array(
            [
                [-1, -0.8, -0.7],
                [0.9, -1, -0.8],
                [1.2, 0.6, -0.6],
                [-0.6, 1.1, -0.9],
                [-1.1, -0.6, 0.8],
                [0.7, -0.9, 1.1],
                [1.0, 0.9, 0.55],
                [-0.85, 1.0, 0.7],
                [0.1, 0.2, -1.15],
                [0.15, -0.1, 1.2],
            ]
        )
        faces = ConvexHull(v).simplices.copy()
        interior = v.mean(axis=0)
    else:
        polygon = np.array(
            [[-1, -1], [1, -1], [1, -0.25], [0.15, -0.25], [0.15, 1], [-1, 1]]
        )
        v = np.r_[np.c_[polygon, np.full(6, -0.6)], np.c_[polygon, np.full(6, 0.6)]]
        triangles = [[0, 1, 2], [0, 2, 3], [0, 3, 5], [3, 4, 5]]
        faces = triangles + [[a + 6, b + 6, c + 6] for a, b, c in triangles]
        for i in range(6):
            j = (i + 1) % 6
            faces.extend([[i, j, j + 6], [i, j + 6, i + 6]])
        faces = np.array(faces)
        interior = np.array([-0.3, -0.5, 0.0])
    for f in faces:
        a, b, c = v[f]
        if np.dot(np.cross(b - a, c - a), interior - a) > 0:
            f[1], f[2] = f[2], f[1]
    scale = np.array([115.0, 80.0, 70.0])
    vv = (v * scale) @ rot.T + centre
    pp = (interior * scale) @ rot.T + centre
    poly = Polyhedron(vv, faces)
    return poly, TetraToHex(StarTets(poly, pp))


def PerturbInterior(cells, amplitude, seed=721):
    """Perturb only interior nodes while preserving the prescribed polyhedral boundary."""
    v, idx = np.unique(np.round(cells.reshape(-1, 3), 10), axis=0, return_inverse=True)
    idx = idx.reshape(-1, 8)
    faces = {}
    for c in idx:
        for f in c[FACES]:
            key = tuple(sorted(f))
            faces[key] = faces.get(key, 0) + 1
    boundary = np.unique([k for f, n in faces.items() if n == 1 for k in f])
    mask = np.ones(len(v), bool)
    mask[boundary] = False
    edges = np.linalg.norm(cells[:, [1, 3, 4]] - cells[:, 0, None], axis=-1)
    h = np.median(edges)
    rng = np.random.default_rng(seed)
    dv = rng.normal(size=(mask.sum(), 3))
    dv /= np.linalg.norm(dv, axis=1)[:, None]
    v[mask] += amplitude * h * dv
    perturbed = v[idx]
    quality = CheckQ1Mesh(perturbed)
    return perturbed, dict(
        **quality, perturbed_vertices=int(mask.sum()), amplitude_h=amplitude
    )


class TerrainModel:
    """Fixed piecewise-planar terrain + two folded interfaces + bounded lens.

    Material interfaces and terrain share mesh faces. Refinement or vertical
    grading leaves every physical interface unchanged. All regional polyhedron
    reference surfaces are obtained by cancelling internal tetrahedron faces.
    """

    densities = np.array([350.0, -120.0, 1600.0, 220.0])

    def __init__(self, n=4):
        y, x = np.meshgrid(
            np.linspace(-360, 360, n + 1), np.linspace(-360, 360, n + 1), indexing="ij"
        )
        self.xy = np.c_[x.ravel(), y.ravel()]
        self.triangulation = Delaunay(self.xy)
        self.triangles = np.sort(self.triangulation.simplices, axis=1)
        x, y = self.xy.T
        terrain = -65 * np.exp(
            -((x + 60) ** 2 + (y - 30) ** 2) / 180**2
        ) + 22 * np.sin(x / 130) * np.cos(y / 150)
        upper = 105 + 35 * np.sin(x / 170) * np.cos(y / 190) + 0.06 * x
        lower = upper + 38 + 12 * np.cos(x / 130 + y / 180)
        self.horizons = np.array([terrain, upper, lower, np.full_like(x, 360)])
        cent = self.xy[self.triangles].mean(axis=1)
        self.lens = (abs(cent[:, 0]) < 165) & (abs(cent[:, 1]) < 145)
        self.centre_tri = cent
        tets, region = self.Tetrahedra()
        self.references = [TetraBoundary(tets[region == i]) for i in range(4)]
        self.bounds = np.array([[-360, 360], [-360, 360], [terrain.min(), 360.0]])

    def Tetrahedra(self, layers=1, growth=1.0):
        widths = growth ** np.arange(layers)
        fractions = np.r_[0, np.cumsum(widths) / sum(widths)]
        tets = []
        regions = []
        for block in range(3):
            for it, tri in enumerate(self.triangles):
                a = self.horizons[block, tri]
                b = self.horizons[block + 1, tri]
                region = (
                    0
                    if block == 0
                    else (3 if block == 2 else (2 if self.lens[it] else 1))
                )
                for lower, upper in zip(fractions[:-1], fractions[1:]):
                    xyz = np.r_[
                        np.c_[self.xy[tri], a + (b - a) * lower],
                        np.c_[self.xy[tri], a + (b - a) * upper],
                    ]
                    for ids in ((0, 1, 2, 3), (1, 2, 3, 4), (2, 3, 4, 5)):
                        tet = xyz[list(ids)]
                        if np.linalg.det((tet[1:] - tet[0]).T) < 0:
                            tet[[1, 2]] = tet[[2, 1]]
                        tets.append(tet)
                        regions.append(region)
        return np.array(tets), np.array(regions)

    def Mesh(self, layers=1, growth=1.0):
        tet, reg = self.Tetrahedra(layers, growth)
        return TetraToHex(tet), np.repeat(reg, 4)

    def HorizonsAt(self, xy):
        xy = np.asarray(xy)
        ids = self.triangulation.find_simplex(xy)
        clipped = np.maximum(ids, 0)
        tf = self.triangulation.transform[clipped]
        b = np.einsum("nij,nj->ni", tf[:, :2], xy - tf[:, 2])
        b = np.c_[b, 1 - b.sum(axis=1)]
        tri = self.triangulation.simplices[clipped]
        hh = np.einsum("kni,ni->nk", self.horizons[:, tri], b)
        return hh, ids

    def PropertyAt(self, points):
        p = np.asarray(points)
        hh, ids = self.HorizonsAt(p[:, :2])
        out = np.zeros(len(p))
        z = p[:, 2]
        for block in range(3):
            mask = (ids >= 0) & (z >= hh[:, block]) & (z < hh[:, block + 1])
            if block == 0:
                out[mask] = self.densities[0]
            elif block == 2:
                out[mask] = self.densities[3]
            else:
                out[mask] = np.where(
                    self.lens[ids[mask]], self.densities[2], self.densities[1]
                )
        return out

    def CalcGravity(self, obs):
        fields = [
            p.CalcGravity(obs, rho) for p, rho in zip(self.references, self.densities)
        ]
        return {key: sum(a[key] for a in fields) for key in fields[0]}


def VoxelMesh(model, n, fractionSamples=1):
    """Build axis-aligned prism bounds and estimate region fractions by subcell sampling."""
    bb = model.bounds
    h = (bb[:, 1] - bb[:, 0]) / n
    ijk = np.array(list(itertools.product(range(n), repeat=3)))
    lo = bb[:, 0] + ijk * h
    bounds = np.stack([lo, lo + h], axis=-1)
    rho = np.zeros(len(lo))
    offsets = (np.arange(fractionSamples) + 0.5) / fractionSamples
    for shift in itertools.product(offsets, repeat=3):
        rho += model.PropertyAt(lo + np.array(shift) * h)
    rho /= fractionSamples**3
    active = rho != 0
    return (
        bounds[active],
        rho[active],
        dict(
            candidate_cells=n**3,
            active_cells=int(active.sum()),
            fraction_samples_per_axis=fractionSamples,
            signed_mass_kg=float(rho.sum() * np.prod(h)),
        ),
    )
