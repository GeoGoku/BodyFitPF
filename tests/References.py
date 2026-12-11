"""Independent analytic reference solutions used only for verification.

Author: Tao Chen
Email: chentaosx@hotmail.com
"""

import itertools
import numpy as np
from scipy.integrate import quad_vec
from scipy.optimize import brentq
from bodyfitpf.Integration import MU0, G


def PrismGravity(obs, bounds, density):
    """Evaluate a constant-density prism with analytic formulas; exclude degenerate coordinate alignments."""
    obs = np.asarray(obs, float)
    u = np.zeros(len(obs))
    g = np.zeros_like(obs)
    t = np.zeros((len(obs), 3, 3))
    for corner in itertools.product(range(2), repeat=3):
        xyz = np.array([bounds[k][corner[k]] for k in range(3)]) - obs
        x, y, z = xyz.T
        r = np.linalg.norm(xyz, axis=1)
        s = (-1) ** (3 - sum(corner))
        with np.errstate(divide="ignore", invalid="ignore"):
            logs = np.log(xyz + r[:, None])
            angles = np.arctan(
                np.stack([y * z / (x * r), x * z / (y * r), x * y / (z * r)], axis=-1)
            )
        if not np.all(np.isfinite(logs)) or not np.all(np.isfinite(angles)):
            raise ValueError("Analytic prism reference excludes degenerate alignments")
        u += s * (
            x * y * logs[:, 2]
            + y * z * logs[:, 0]
            + z * x * logs[:, 1]
            - 0.5 * np.sum(xyz * xyz * angles, axis=1)
        )
        for i in range(3):
            j, k = [q for q in range(3) if q != i]
            g[:, i] -= s * (
                xyz[:, j] * logs[:, k]
                + xyz[:, k] * logs[:, j]
                - xyz[:, i] * angles[:, i]
            )
            t[:, i, i] -= s * angles[:, i]
        for i, j, k in ((0, 1, 2), (0, 2, 1), (1, 2, 0)):
            t[:, i, j] += s * logs[:, k]
            t[:, j, i] = t[:, i, j]
    return dict(
        potential_m2_s2=G * density * u,
        gravity_mGal=G * density * 1e5 * g,
        gradient_E=G * density * 1e9 * t,
    )


def SphereGravity(obs, centre, radius, density):
    """Return exact exterior U, g and T for a uniform sphere; inputs use m and kg/m^3."""
    r = np.asarray(centre) - np.asarray(obs)
    r2 = np.sum(r * r, axis=1)
    if np.any(r2 <= radius**2):
        raise ValueError("Exterior sphere reference only")
    mass = 4 * np.pi / 3 * radius**3 * density
    t = (
        3 * r[:, :, None] * r[:, None, :] / r2[:, None, None] ** 2.5
        - np.eye(3) / r2[:, None, None] ** 1.5
    )
    return dict(
        potential_m2_s2=G * mass / np.sqrt(r2),
        gravity_mGal=G * mass * 1e5 * r / r2[:, None] ** 1.5,
        gradient_E=G * mass * 1e9 * t,
    )


def SphereMagnetization(chi, backgroundNT, remanence=(0, 0, 0)):
    """Return uniform M (A/m) from the isotropic shape tensor I/3 and a scalar or tensor susceptibility."""
    c = np.asarray(chi, float)
    if c.ndim == 0:
        c = float(c) * np.eye(3)
    rhs = c @ (np.asarray(backgroundNT) * 1e-9 / MU0) + remanence
    return np.linalg.solve(np.eye(3) + c / 3, rhs)


def DipoleMagnetic(obs, centre, moment):
    """Magnetic moment A m2; analytic scalar potential and B, exterior only."""
    r = np.asarray(obs) - centre
    r2 = np.sum(r * r, axis=1)
    mr = r @ moment
    return dict(
        potential_A=mr / r2**1.5 / (4 * np.pi),
        field_nT=100
        * (3 * r * mr[:, None] / r2[:, None] ** 2.5 - moment / r2[:, None] ** 1.5),
    )


class Polyhedron:
    def __init__(self, vertices, faces):
        v = np.asarray(vertices, float)
        f = np.asarray(faces, int)
        if v.ndim != 2 or v.shape[1] != 3 or not np.all(np.isfinite(v)):
            raise ValueError("Finite vertices (n,3) required")
        if f.ndim != 2 or f.shape[1] != 3 or f.min() < 0 or f.max() >= len(v):
            raise ValueError("Triangle indices required")
        tri = v[f]
        normal = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        area2 = np.linalg.norm(normal, axis=1)
        if np.any(area2 <= 0):
            raise ValueError("Degenerate triangle")
        normal /= area2[:, None]
        edges = {}
        for k, face in enumerate(f):
            for a, b in zip(face, np.roll(face, -1)):
                key = tuple(sorted((a, b)))
                e = (v[b] - v[a]) / np.linalg.norm(v[b] - v[a])
                entry = edges.setdefault(key, [])
                entry.append((a, b, np.outer(normal[k], np.cross(e, normal[k]))))
        for entries in edges.values():
            if len(entries) != 2 or entries[0][:2] != entries[1][:2][::-1]:
                raise ValueError(
                    "Surface is not a closed consistently oriented manifold"
                )
        centre = v.mean(axis=0)
        t = tri - centre
        vol = np.einsum("fi,fi->f", t[:, 0], np.cross(t[:, 1], t[:, 2])).sum() / 6
        if vol <= 0:
            raise ValueError("Outward orientation and positive signed volume required")
        self.vertices, self.faces, self.volume = v, f, float(vol)
        self.face_dyad = normal[:, :, None] * normal[:, None, :]
        self.edge_nodes = np.array(list(edges))
        self.edge_dyad = np.array(
            [sum(e[2] for e in entries) for entries in edges.values()]
        )
        if np.max(abs(self.edge_dyad - self.edge_dyad.transpose(0, 2, 1))) > 1e-12:
            raise ValueError("Inconsistent edge dyads")
        self.edge_length = np.linalg.norm(
            v[self.edge_nodes[:, 1]] - v[self.edge_nodes[:, 0]], axis=1
        )

    def CalcGravity(self, obs, density):
        o = np.atleast_2d(np.asarray(obs, float))
        outputs = []
        for start in range(0, len(o), 64):
            r = self.vertices[None] - o[start : start + 64, None, :]
            dist = np.linalg.norm(r, axis=-1)
            if np.any(dist == 0):
                raise ValueError("Receiver on vertex")
            a, b, c = [r[:, self.faces[:, i]] for i in range(3)]
            na, nb, nc = [dist[:, self.faces[:, i]] for i in range(3)]
            numerator = np.einsum("ofi,ofi->of", a, np.cross(b, c))
            denominator = (
                na * nb * nc
                + na * np.sum(b * c, axis=-1)
                + nb * np.sum(c * a, axis=-1)
                + nc * np.sum(a * b, axis=-1)
            )
            omega = 2 * np.arctan2(numerator, denominator)
            total = dist[:, self.edge_nodes].sum(axis=-1)
            gap = total - self.edge_length
            if np.any(gap <= 0):
                raise ValueError("Receiver on edge or precision lost near edge")
            log = np.log1p(2 * self.edge_length / gap)
            re = r[:, self.edge_nodes[:, 0]]
            rf = a
            er = np.einsum("eij,oej->oei", self.edge_dyad, re)
            fr = np.einsum("fij,ofj->ofi", self.face_dyad, rf)
            u = 0.5 * (
                np.sum(np.sum(re * er, axis=-1) * log, axis=1)
                - np.sum(np.sum(rf * fr, axis=-1) * omega, axis=1)
            )
            g = -np.einsum("oei,oe->oi", er, log) + np.einsum("ofi,of->oi", fr, omega)
            tensor = np.einsum("eij,oe->oij", self.edge_dyad, log) - np.einsum(
                "fij,of->oij", self.face_dyad, omega
            )
            outputs.append((u, g, tensor))
        return dict(
            potential_m2_s2=G * density * np.concatenate([a[0] for a in outputs]),
            gravity_mGal=G * density * 1e5 * np.concatenate([a[1] for a in outputs]),
            gradient_E=G * density * 1e9 * np.concatenate([a[2] for a in outputs]),
        )


def TetraBoundary(tets):
    """Cancel matching internal triangular faces of a nonoverlapping tetra mesh."""
    v, idx = np.unique(
        np.round(np.asarray(tets).reshape(-1, 3), 10), axis=0, return_inverse=True
    )
    idx = idx.reshape(-1, 4)
    boundary = {}
    for ids in idx:
        for opposite in range(4):
            face = np.delete(ids, opposite).copy()
            a, b, c = v[face]
            if np.dot(np.cross(b - a, c - a), v[ids[opposite]] - a) > 0:
                face = face[[0, 2, 1]]
            key = tuple(sorted(face))
            if key in boundary:
                del boundary[key]
            else:
                boundary[key] = face
    return Polyhedron(v, np.array(list(boundary.values())))


def PrismSum(obs, bounds, densities):
    """Vectorized analytic rectangular-prism sum, exterior nonaligned stations.

    Nagy et al. (2000), same independent expression as forward_references.prism.
    No point-mass approximation is used for the voxel comparison.
    """
    import itertools

    o = np.asarray(obs, float)
    bounds = np.asarray(bounds, float)
    rho = np.broadcast_to(np.asarray(densities, float), (len(bounds),))
    u = np.zeros(len(o))
    g = np.zeros_like(o)
    t = np.zeros((len(o), 3, 3))
    for start in range(0, len(o), 8):
        for j0 in range(0, len(bounds), 256):
            bb = bounds[j0 : j0 + 256]
            den = rho[j0 : j0 + 256]
            for corner in itertools.product(range(2), repeat=3):
                xyz = (
                    np.stack([bb[:, k, corner[k]] for k in range(3)], axis=-1)[None]
                    - o[start : start + 8, None, :]
                )
                x, y, z = np.moveaxis(xyz, -1, 0)
                r = np.linalg.norm(xyz, axis=-1)
                sign = (-1) ** (3 - sum(corner))
                with np.errstate(divide="ignore", invalid="ignore"):
                    logs = np.log(xyz + r[..., None])
                    angles = np.arctan(
                        np.stack(
                            [y * z / (x * r), x * z / (y * r), x * y / (z * r)], axis=-1
                        )
                    )
                if not np.all(np.isfinite(logs)) or not np.all(np.isfinite(angles)):
                    raise ValueError(
                        "Prism reference excludes coordinate/vertex alignments"
                    )
                u[start : start + 8] += np.sum(
                    sign
                    * den
                    * (
                        x * y * logs[..., 2]
                        + y * z * logs[..., 0]
                        + z * x * logs[..., 1]
                        - 0.5 * np.sum(xyz * xyz * angles, axis=-1)
                    ),
                    axis=1,
                )
                for i in range(3):
                    j, k = [a for a in range(3) if a != i]
                    g[start : start + 8, i] -= np.sum(
                        sign
                        * den
                        * (
                            xyz[..., j] * logs[..., k]
                            + xyz[..., k] * logs[..., j]
                            - xyz[..., i] * angles[..., i]
                        ),
                        axis=1,
                    )
                    t[start : start + 8, i, i] -= np.sum(
                        sign * den * angles[..., i], axis=1
                    )
                for i, j, k in ((0, 1, 2), (0, 2, 1), (1, 2, 0)):
                    t[start : start + 8, i, j] += np.sum(
                        sign * den * logs[..., k], axis=1
                    )
    for i, j in ((0, 1), (0, 2), (1, 2)):
        t[:, j, i] = t[:, i, j]
    return dict(potential_m2_s2=G * u, gravity_mGal=G * 1e5 * g, gradient_E=G * 1e9 * t)


def EllipsoidGravity(obs, centre, axes, density, rotation=None):
    """Uniform ellipsoid: independent 1-D ellipsoidal integral, exterior only.

    This is a semi-analytic reference: adaptive 1-D integration at tight tolerance,
    NOT a finite polyhedron approximation or a second 3-D volume integration.
    """
    from scipy.integrate import quad_vec
    from scipy.optimize import brentq

    rot = np.eye(3) if rotation is None else np.asarray(rotation)
    length = max(axes)
    a = np.asarray(axes) / length
    a2 = a * a
    local = (np.asarray(obs) - centre) @ rot / length
    values = []
    coef = np.pi * G * density * np.prod(a)
    for x in local:
        if np.sum(x * x / a2) <= 1:
            raise ValueError("Exterior ellipsoid reference only")
        lam = brentq(
            lambda s: np.sum(x * x / (a2 + s)) - 1, 0, float(np.dot(x, x)), xtol=1e-13
        )

        def integrand(s):
            d = a2 + s
            inv = 1 / np.sqrt(np.prod(d))
            return np.r_[(1 - np.sum(x * x / d)) * inv, inv / d]

        integ, err = quad_vec(integrand, lam, np.inf, epsabs=2e-12, epsrel=2e-12)
        if err > 1e-9:
            raise RuntimeError("Ellipsoid reference integral did not converge")
        d = a2 + lam
        delta = np.sqrt(np.prod(d))
        denom = np.sum(x * x / d**2)
        u = coef * length**2 * integ[0]
        g = -2 * coef * length * x * integ[1:]
        tensor = (
            -2
            * coef
            * (np.diag(integ[1:]) - 2 * np.outer(x / d, x / d) / (delta * denom))
        )
        values.append((u, rot @ g, rot @ tensor @ rot.T))
    return dict(
        potential_m2_s2=np.array([a[0] for a in values]),
        gravity_mGal=np.array([a[1] for a in values]) * 1e5,
        gradient_E=np.array([a[2] for a in values]) * 1e9,
    )


def EllipsoidDemag(axes, rotation=None):
    """Integrate independent ellipsoid demagnetizing factors and rotate the (3, 3) tensor."""
    a = np.asarray(axes, float) / max(axes)
    if a.shape != (3,) or np.min(a) <= 0:
        raise ValueError("Three positive semi-axes required")
    vals, err = quad_vec(
        lambda s: 1 / ((a * a + s) * np.sqrt(np.prod(a * a + s))),
        0,
        np.inf,
        epsabs=2e-12,
        epsrel=2e-12,
    )
    if err > 1e-9:
        raise RuntimeError("Demagnetizing factors did not converge")
    n = np.prod(a) * vals / 2
    rot = np.eye(3) if rotation is None else np.asarray(rotation)
    return rot @ np.diag(n) @ rot.T


def EllipsoidMagnetization(axes, rotation, chi, backgroundNT, remanence=(0, 0, 0)):
    """Return uniform analytic M (A/m) and shape tensor N for a linear magnetic ellipsoid."""
    c = np.asarray(chi, float)
    if c.ndim == 0:
        c = c * np.eye(3)
    n = EllipsoidDemag(axes, rotation)
    m = np.linalg.solve(
        np.eye(3) + c @ n, c @ (np.asarray(backgroundNT) * 1e-9 / MU0) + remanence
    )
    return m, n


def EllipsoidMagnetic(obs, centre, axes, magnetization, rotation=None):
    """Calculate exterior phi (A), B (nT) and its gradient (nT/m) from independent 1-D ellipsoid integrals."""
    rot = np.eye(3) if rotation is None else np.asarray(rotation)
    length = max(axes)
    a = np.asarray(axes) / length
    a2 = a * a
    local = (np.asarray(obs) - centre) @ rot / length
    m = rot.T @ np.asarray(magnetization)
    values = []
    coef = -2 * np.pi * np.prod(a)
    for x in local:
        if np.sum(x * x / a2) <= 1:
            raise ValueError("Exterior reference only")
        lam = brentq(
            lambda s: np.sum(x * x / (a2 + s)) - 1, 0, float(x @ x), xtol=1e-13
        )
        integ, err = quad_vec(
            lambda s: 1 / ((a2 + s) * np.sqrt(np.prod(a2 + s))),
            lam,
            np.inf,
            epsabs=2e-12,
            epsrel=2e-12,
        )
        if err > 1e-9:
            raise RuntimeError("Exterior ellipsoid integrals did not converge")
        d = a2 + lam
        delta = np.sqrt(np.prod(d))
        v = x / d
        s = np.sum(v * v)
        lk = 2 * v / s
        grad = coef * length * x * integ
        hess = coef * (np.diag(integ) - 2 * np.outer(v, v) / (delta * s))
        third = np.empty((3, 3, 3))
        aa = 1 / (delta * s)
        for k in range(3):
            dv = -x / d**2 * lk[k]
            dv[k] += 1 / d[k]
            ds = 2 * x[k] / d[k] ** 2 - 2 * np.sum(x * x / d**3) * lk[k]
            da = -aa * (0.5 * np.sum(1 / d) * lk[k] + ds / s)
            third[:, :, k] = (
                coef
                * (
                    -np.diag(1 / (d * delta)) * lk[k]
                    - 2 * (np.outer(dv, v) + np.outer(v, dv)) * aa
                    - 2 * np.outer(v, v) * da
                )
                / length
            )
        values.append(
            (
                -grad @ m / (4 * np.pi),
                100 * rot @ (hess @ m),
                100 * rot @ np.einsum("ijk,j->ik", third, m) @ rot.T,
            )
        )
    return dict(
        potential_A=np.array([v[0] for v in values]),
        field_nT=np.array([v[1] for v in values]),
        gradient_nT_m=np.array([v[2] for v in values]),
    )


def PolyhedronMagnetic(poly, obs, magnetization):
    """Constant M exterior reference, analytic through magnetic gradients."""
    o = np.atleast_2d(np.asarray(obs))
    m = np.asarray(magnetization)
    grav = poly.CalcGravity(o, 1.0)
    potential = -(grav["gravity_mGal"] / (G * 1e5)) @ m / (4 * np.pi)
    field = 100 * np.einsum("oij,j->oi", grav["gradient_E"] / (G * 1e9), m)
    gradients = []
    for point in o:
        r = poly.vertices - point
        dist = np.linalg.norm(r, axis=1)
        a, b, c = [r[poly.faces[:, i]] for i in range(3)]
        na, nb, nc = [dist[poly.faces[:, i]] for i in range(3)]
        numerator = np.sum(a * np.cross(b, c), axis=1)
        denom = (
            na * nb * nc
            + na * np.sum(b * c, axis=1)
            + nb * np.sum(c * a, axis=1)
            + nc * np.sum(a * b, axis=1)
        )
        dn = -(np.cross(b, c) + np.cross(c, a) + np.cross(a, b))
        dd = -(
            a / na[:, None] * (nb * nc + np.sum(b * c, axis=1))[:, None]
            + b / nb[:, None] * (nc * na + np.sum(c * a, axis=1))[:, None]
            + c / nc[:, None] * (na * nb + np.sum(a * b, axis=1))[:, None]
            + na[:, None] * (b + c)
            + nb[:, None] * (c + a)
            + nc[:, None] * (a + b)
        )
        domega = (
            2
            * (denom[:, None] * dn - numerator[:, None] * dd)
            / (denom**2 + numerator**2)[:, None]
        )
        en = poly.edge_nodes
        total = dist[en].sum(axis=1)
        length = poly.edge_length
        dlog = (
            2
            * length[:, None]
            * np.sum(r[en] / dist[en, None], axis=1)
            / (total**2 - length**2)[:, None]
        )
        third = np.einsum("eij,ek->ijk", poly.edge_dyad, dlog) - np.einsum(
            "fij,fk->ijk", poly.face_dyad, domega
        )
        gradients.append(100 * np.einsum("ijk,j->ik", third, m))
    return dict(
        potential_A=potential, field_nT=field, gradient_nT_m=np.array(gradients)
    )
