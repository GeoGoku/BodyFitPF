"""Independent checks for the unified Q1/Q2 magnetic extension.

Regression checks for Q2 geometry, material rotations, magnetic derivatives and numerical controls.

Author: Tao Chen
Email: chentaosx@hotmail.com
"""

import unittest
import numpy as np
from scipy.spatial.transform import Rotation
from bodyfitpf.Mesh import (
    MappedSurfaceQuadrature,
    MappedQuadrature,
    MappedCentres,
    CheckExterior,
    MappedBasis,
    Q2_POINTS,
)
from bodyfitpf.Mesh import SIGNS, Q1SurfaceQuadrature
from tests.Models import EllipsoidMesh, IrregularBody
from bodyfitpf.Gravity import CalcGravity
from bodyfitpf.Magnetic import CalcMagnetic, CalcMagneticScenarios
from bodyfitpf.Magnetization import (
    DemagOperator,
    SusceptibilityTensor,
    SolveMagnetization,
)
from tests.References import (
    EllipsoidDemag,
    EllipsoidMagnetization,
    EllipsoidMagnetic,
    PolyhedronMagnetic,
)
from tests.References import DipoleMagnetic


class PublicationTests(unittest.TestCase):
    def test_invalid_numerical_controls_rejected(self):
        from bodyfitpf.Gravity import CalcAdaptiveGravity
        from bodyfitpf.Magnetic import CalcTotalField

        cells = SIGNS[None].astype(float)
        obs = np.array([[0.0, 0.0, -3.0]])
        for tolerance in (
            (np.nan, 1e-5, 1e-3),
            (1e-9, np.inf, 1e-3),
            (1e-9, 1e-5),
            (-1.0, 1.0, 1.0),
        ):
            with self.subTest(tolerance=tolerance), self.assertRaises(ValueError):
                CalcAdaptiveGravity(obs, cells, 1000, atol=tolerance)
        for depth in (-1, 1.5, True):
            with self.subTest(depth=depth), self.assertRaises(ValueError):
                CalcAdaptiveGravity(obs, cells, 1000, maxDepth=depth)
        with self.assertRaises(ValueError):
            CalcTotalField(1.0, 2.0)

    def test_invalid_magnetic_controls_rejected(self):
        cells = SIGNS[None].astype(float)
        for options in (
            {"rtol": np.nan},
            {"rtol": 0.0},
            {"maxiter": 0},
            {"maxiter": 2.5},
        ):
            with self.subTest(options=options), self.assertRaises(ValueError):
                SolveMagnetization(cells, 0.1, [0.0, 0.0, 50000.0], **options)
        for options in (
            {"maxMemoryMb": np.nan},
            {"maxMemoryMb": -1},
            {"nearAtol": np.inf},
            {"order": 2.5},
        ):
            with self.subTest(options=options), self.assertRaises(ValueError):
                DemagOperator(cells, **options)
        with self.assertRaises(ValueError):
            SusceptibilityTensor([0.1, 0.2, 0.3], [0.0, np.nan, 0.0])

    def test_surface_divergence_and_q1_equivalence(self):
        for degree in (1, 2):
            c = EllipsoidMesh(2, degree)
            q, a = MappedSurfaceQuadrature(c, 6)
            _, w = MappedQuadrature(c, degree, 6)
            np.testing.assert_allclose(a.sum(axis=1), 0, atol=2e-10)
            np.testing.assert_allclose(
                np.sum(q * a, axis=(1, 2)) / 3, w.sum(axis=1), rtol=2e-13
            )
        c = EllipsoidMesh(2, 1)
        q, a = MappedSurfaceQuadrature(c, 5)
        q0, a0 = Q1SurfaceQuadrature(c, 5)
        np.testing.assert_allclose(
            np.einsum("cqi,cqj->cij", q, a),
            np.einsum("cqi,cqj->cij", q0, a0),
            rtol=1e-12,
            atol=1e-9,
        )

    def test_references_derivatives_and_sphere(self):
        obs = np.array([[13.0, 21.0, -20.0], [117.0, -32.0, 45.0], [-63.0, 97.0, 12.0]])
        centre = np.array([0, 0, 180])
        axes = np.array([125, 80, 48])
        rot = Rotation.from_euler("xyz", [23, 31, 17], degrees=True).as_matrix()
        m = np.array([12.0, -7.0, 18.0])
        p, _ = IrregularBody(True)
        for fn in (
            lambda x: EllipsoidMagnetic(x, centre, axes, m, rot),
            lambda x: PolyhedronMagnetic(p, x, m),
        ):
            ref = fn(obs)
            h = 0.02
            for k in range(3):
                step = np.eye(3)[k] * h
                fd = (
                    fn(obs - 2 * step)["field_nT"]
                    - 8 * fn(obs - step)["field_nT"]
                    + 8 * fn(obs + step)["field_nT"]
                    - fn(obs + 2 * step)["field_nT"]
                ) / (12 * h)
                np.testing.assert_allclose(
                    fd, ref["gradient_nT_m"][:, :, k], rtol=3e-8, atol=2e-9
                )
            np.testing.assert_allclose(
                ref["gradient_nT_m"],
                ref["gradient_nT_m"].transpose(0, 2, 1),
                atol=1e-11,
            )
            np.testing.assert_allclose(
                np.trace(ref["gradient_nT_m"], axis1=1, axis2=2), 0, atol=1e-11
            )
        n = EllipsoidDemag([100] * 3)
        np.testing.assert_allclose(n, np.eye(3) / 3, atol=2e-13)
        e = EllipsoidMagnetic(obs, centre, [100] * 3, m)
        d = DipoleMagnetic(obs, centre, m * 4 * np.pi / 3 * 100**3)
        np.testing.assert_allclose(e["field_nT"], d["field_nT"], rtol=2e-12)
        np.testing.assert_allclose(e["potential_A"], d["potential_A"], rtol=2e-12)

    def test_q2_geometry_classification_and_magnetic_kernel(self):
        c = EllipsoidMesh(2, 2)
        obs = np.array([[10.0, 20.0, -20.0], [112.0, 15.0, 23.0]])
        CheckExterior(obs, c)
        with self.assertRaises(ValueError):
            CheckExterior(MappedCentres(c)[:1], c)
        m = np.broadcast_to([12.0, -7.0, 18.0], (len(c), 3))
        one = CalcMagnetic(obs, c, m, 6)
        many = CalcMagneticScenarios(obs, c, np.array([m, 2 * m]), 6)
        for k in one:
            np.testing.assert_allclose(many[k][0], one[k], rtol=5e-13, atol=1e-11)
        np.testing.assert_allclose(many["field_nT"][1], 2 * one["field_nT"], rtol=5e-13)
        # Q2 representation of an affine box agrees with its Q1 representation.
        q1 = SIGNS[None] * [20, 30, 40] + [0, 0, 180]
        q2 = Q2_POINTS[None] * [20, 30, 40] + [0, 0, 180]
        for f, prop in ((CalcGravity, 2000.0), (CalcMagnetic, [12.0, -7.0, 18.0])):
            a = f(obs, q1, prop, 8)
            b = f(obs, q2, prop, 8)
            for k in a:
                np.testing.assert_allclose(a[k], b[k], rtol=2e-12, atol=1e-12)

    def test_q2_self_term_and_noncommuting_anisotropy(self):
        c = Q2_POINTS[None] * 20 + [0, 0, 180]
        d, info = DemagOperator(c, 8)
        np.testing.assert_allclose(d, -np.eye(3) / 3, atol=2e-10)
        axes = [125, 80, 48]
        rot = Rotation.from_euler("xyz", [23, 31, 17], degrees=True).as_matrix()
        chi = SusceptibilityTensor([0.3, 1.2, 2.1], [20, 35, -25])
        b = np.array([22500.0, 7500.0, 44017.042154])
        mr = np.array([12.0, -18.0, 6.0])
        m, n = EllipsoidMagnetization(axes, rot, chi, b, mr)
        self.assertGreater(np.linalg.norm(chi @ n - n @ chi), 0.01)
        got, st = SolveMagnetization(c, chi, b, mr, operator=-n)
        np.testing.assert_allclose(got[0], m, rtol=1e-11)


if __name__ == "__main__":
    unittest.main()
