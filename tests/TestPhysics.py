"""Physics tests for the forward-only extension: python RunTests.py.

Physical regression tests for the exterior kernels, exact total-field conversion and self-action.

Author: Tao Chen
Email: chentaosx@hotmail.com
"""

import unittest
import numpy as np
from scipy.spatial.transform import Rotation
from bodyfitpf.Gravity import CalcGravity
from bodyfitpf.Magnetic import CalcMagnetic, CalcMagneticScenarios, CalcTotalField
from bodyfitpf.Integration import MU0
from bodyfitpf.Mesh import CellsFromNodes, SplitHex, CheckQ1Mesh, TerrainMesh
from tests.References import PrismGravity
from bodyfitpf.Magnetization import (
    DemagOperator,
    SolveMagnetization,
    SusceptibilityTensor,
)
from bodyfitpf.Integration import GravSensitivity, GravLinearOperator


def BoxMesh(bounds=((-80, 100), (-65, 90), (80, 210))):
    z, y, x = np.meshgrid(bounds[2], bounds[1], bounds[0], indexing="ij")
    return CellsFromNodes(np.stack([x, y, z], axis=-1))


class Physics(unittest.TestCase):
    def setUp(self):
        self.c = BoxMesh()
        self.o = np.array([[11.0, 23.0, -80.0], [-200, 37, -60], [135, 270, -25]])

    def assertRelative(self, a, b, tol=1e-8):
        self.assertLess(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-30), tol)

    def test_all_gravity_prism(self):
        a = CalcGravity(self.o, self.c, 2100, order=16)
        b = PrismGravity(self.o, ((-80, 100), (-65, 90), (80, 210)), 2100)
        for key in a:
            self.assertRelative(a[key], b[key], 1e-10)

    def test_potential_to_gravity_and_tensor(self):
        # Both derivative identities, with physical output-unit conversion.
        h = 0.02
        a = CalcGravity(self.o, self.c, 2100, order=12)
        for j in range(3):
            shift = np.eye(3)[j] * h
            p = CalcGravity(self.o + shift, self.c, 2100, order=12)
            m = CalcGravity(self.o - shift, self.c, 2100, order=12)
            self.assertRelative(
                (p["potential_m2_s2"] - m["potential_m2_s2"]) / (2 * h) * 1e5,
                a["gravity_mGal"][:, j],
                1e-7,
            )
            self.assertRelative(
                (p["gravity_mGal"] - m["gravity_mGal"]) / (2 * h) * 1e4,
                a["gradient_E"][:, :, j],
                1e-7,
            )

    def test_magnetic_potential_field_gradient(self):
        h = 0.02
        m0 = np.array([1.7, -3.2, 4.1])
        a = CalcMagnetic(self.o, self.c, m0, order=12)
        for j in range(3):
            shift = np.eye(3)[j] * h
            p = CalcMagnetic(self.o + shift, self.c, m0, order=12)
            m = CalcMagnetic(self.o - shift, self.c, m0, order=12)
            self.assertRelative(
                -(p["potential_A"] - m["potential_A"]) / (2 * h) * MU0 * 1e9,
                a["field_nT"][:, j],
                1e-7,
            )
            self.assertRelative(
                (p["field_nT"] - m["field_nT"]) / (2 * h),
                a["gradient_nT_m"][:, :, j],
                1e-7,
            )
        self.assertLess(
            np.max(abs(np.trace(a["gradient_nT_m"], axis1=1, axis2=2))), 1e-12
        )

    def test_shared_geometric_magnetic_operator(self):
        c = np.r_[self.c, self.c + [220, 30, 80]]
        models = np.array([[[1, 2, 3], [-2, 3, 1]], [[0, 1, -2], [2, 0, 5]]], float)
        many = CalcMagneticScenarios(self.o, c, models, order=9)
        for j, m in enumerate(models):
            single = CalcMagnetic(self.o, c, m, order=9)
            for key in single:
                self.assertRelative(many[key][j], single[key], 1e-13)

    def test_rotation_covariance_and_translation(self):
        q = Rotation.from_euler("xyz", [31, -23, 57], degrees=True).as_matrix()
        shift = np.array([452.0, -231.0, 171.0])
        m = np.array([3.0, -1.0, 4.0])
        g = CalcGravity(self.o, self.c, 1000, order=12)
        b = CalcMagnetic(self.o, self.c, m, order=12)
        gg = CalcGravity(self.o @ q.T + shift, self.c @ q.T + shift, 1000, order=12)
        bb = CalcMagnetic(self.o @ q.T + shift, self.c @ q.T + shift, q @ m, order=12)
        self.assertRelative(gg["gravity_mGal"], g["gravity_mGal"] @ q.T, 1e-12)
        self.assertRelative(gg["gradient_E"], q @ g["gradient_E"] @ q.T, 1e-12)
        self.assertRelative(bb["field_nT"], b["field_nT"] @ q.T, 1e-12)
        self.assertRelative(bb["gradient_nT_m"], q @ b["gradient_nT_m"] @ q.T, 1e-12)

    def test_self_demag_and_off_diagonal_blocks(self):
        c = BoxMesh(((-1, 1), (-1, 1), (-1, 1)))
        d, info = DemagOperator(c, order=24)
        self.assertRelative(d, -np.eye(3) / 3, 1e-12)
        # For a single collocation cube, this is an algebraic reference; it is
        # NOT a claim that the continuous cube magnetization is uniform.
        chi = SusceptibilityTensor([0.2, 0.8, 1.6], [30, 40, 10])
        b0 = np.array([20000.0, 5000.0, 40000.0])
        mr = np.array([2.0, -3.0, 1.0])
        m, sol = SolveMagnetization(c, chi, b0, mr, operator=d)
        exact = np.linalg.solve(np.eye(3) + chi / 3, chi @ (b0 * 1e-9 / MU0) + mr)
        self.assertRelative(m[0], exact, 1e-12)
        # An independent exterior volume integral validates surface-charge sign
        # and all source-target entries, not just the scalar self trace.
        cc = np.concatenate([self.c, self.c + [400, 80, 50]])
        dd, _ = DemagOperator(cc, order=16)
        h = CalcMagnetic(cc[:1].mean(axis=1), cc[1:], np.eye(3)[0], order=16)[
            "field_nT"
        ][0] / (MU0 * 1e9)
        self.assertRelative(dd[:3, 3], h, 1e-10)
        # Rotating both the geometry and material must rotate the solution.
        q = Rotation.from_euler("xyz", [20, 15, -35], degrees=True).as_matrix()
        dr, _ = DemagOperator(c @ q.T, order=24)
        mm, _ = SolveMagnetization(c @ q.T, q @ chi @ q.T, q @ b0, q @ mr, operator=dr)
        self.assertRelative(mm[0], q @ m[0], 1e-12)

    def test_exact_total_field(self):
        b = np.array([50000.0, 0.0, 0.0])
        a = np.array([[0, 10000.0, 0], [5000.0, 0, 0], [-70000.0, 0, 0], [0, 1e-5, 0]])
        out = CalcTotalField(a, b)
        self.assertRelative(
            out["exact_nT"][:3], np.linalg.norm(a[:3] + b, axis=1) - 50000, 1e-13
        )
        self.assertAlmostEqual(out["exact_nT"][0], 990.19513592785, places=8)
        self.assertGreater(out["exact_nT"][-1], 0)
        self.assertTrue(np.all(out["projection_error_nT"] >= -1e-10))

    def test_domain_and_geometry_guards(self):
        with self.assertRaises(ValueError):
            CalcGravity(self.c.mean(axis=1), self.c, 1000)
        with self.assertRaises(ValueError):
            CalcMagnetic(self.c[:1, 0], self.c, [1, 2, 3])
        with self.assertRaises(ValueError):
            CheckQ1Mesh(self.c * np.array([-1, 1, 1]))
        # Exact splitting preserves the original Q1 physical domain.
        c = self.c.copy()
        c[0, 6] += [10, -5, 20]
        a = CalcGravity(self.o, c, 1000, order=14)
        b = CalcGravity(self.o, SplitHex(c[0]), 1000, order=10)
        for key in a:
            self.assertRelative(a[key], b[key], 1e-10)
        _, cc, _, _ = TerrainMesh(6)
        self.assertGreater(CheckQ1Mesh(cc)["min_sampled_scaled_jacobian"], 0)

    def test_potential_matrix_free_adjoint(self):
        components = ("potential", "gz", "gzz")
        a = GravSensitivity(self.o, self.c, components, order=8)
        op = GravLinearOperator(self.o, self.c, components, order=8)
        dense = np.vstack([a[k] for k in components])
        v = np.linspace(-1, 1, 9)
        self.assertRelative(op @ np.array([2.0]), dense[:, 0] * 2, 1e-14)
        self.assertRelative(op.rmatvec(v), dense.T @ v, 1e-14)


if __name__ == "__main__":
    unittest.main(verbosity=2)
