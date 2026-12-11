"""Check the public model/observation interface and plain-text data exchange.

Author: Tao Chen
Email: chentaosx@hotmail.com
"""

from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
import numpy as np
from bodyfitpf import Grav3DFwdInCCS, Mag3DFwdInCCS, EllipsoidMesh
from bodyfitpf.FileIO import (
    SaveModel,
    LoadModel,
    LoadStations,
    SaveGravity,
    SaveMagnetic,
)
from tests.TestPhysics import BoxMesh
from tests.References import PrismGravity, EllipsoidMagnetic


class InterfaceTests(unittest.TestCase):
    def test_gravity_grid_against_prism_and_input_preservation(self):
        model = SimpleNamespace(cells=BoxMesh(), density=2100.0)
        obs = SimpleNamespace(
            x=np.array([[-200.0, 135.0]]), y=np.array([[23.0], [270.0]]), z=-180.0
        )
        result = Grav3DFwdInCCS(model, obs, order=16)
        reference = PrismGravity(
            np.array(
                [
                    [-200.0, 23.0, -180.0],
                    [135.0, 23.0, -180.0],
                    [-200.0, 270.0, -180.0],
                    [135.0, 270.0, -180.0],
                ]
            ),
            ((-80, 100), (-65, 90), (80, 210)),
            2100,
        )
        self.assertFalse(hasattr(obs, "gravity"))
        self.assertEqual(result.gradient.shape, (2, 2, 3, 3))
        for value, key in [
            (result.potential, "potential_m2_s2"),
            (result.gravity, "gravity_mGal"),
            (result.gradient, "gradient_E"),
        ]:
            np.testing.assert_allclose(
                value.reshape(reference[key].shape),
                reference[key],
                rtol=1e-10,
                atol=1e-12,
            )
        with tempfile.TemporaryDirectory() as directory:
            SaveGravity(result, Path(directory) / "Gravity.txt")
            table = np.loadtxt(Path(directory) / "Gravity.txt")
            self.assertEqual(table.shape, (4, 13))
            np.testing.assert_array_equal(table[:, 3], result.potential.ravel())

    def test_magnetic_grid_against_analytic_sphere(self):
        model = SimpleNamespace(
            cells=EllipsoidMesh(3, 2), magnetization=np.array([12.0, -7.0, 18.0])
        )
        obs = SimpleNamespace(x=np.array([[-100.0, 100.0]]), y=17.0, z=-80.0)
        background = np.array([22500.0, 7500.0, 44017.042154])
        result = Mag3DFwdInCCS(model, obs, order=8, background=background)
        reference = EllipsoidMagnetic(
            np.array([[-100.0, 17.0, -80.0], [100.0, 17.0, -80.0]]),
            [0.0, 0.0, 180.0],
            [100.0, 100.0, 100.0],
            model.magnetization,
        )
        self.assertEqual(result.deltaT.shape, (1, 2))
        for value, key in [
            (result.potential, "potential_A"),
            (result.field, "field_nT"),
            (result.gradient, "gradient_nT_m"),
        ]:
            relative = np.linalg.norm(
                value.reshape(reference[key].shape) - reference[key]
            ) / np.linalg.norm(reference[key])
            self.assertLess(relative, 0.004)
        np.testing.assert_allclose(
            result.deltaT,
            np.linalg.norm(result.field + background, axis=-1)
            - np.linalg.norm(background),
            atol=1e-11,
        )
        with self.assertRaises(ValueError):
            Mag3DFwdInCCS(model, obs, background=np.ones((4, 3)))
        with tempfile.TemporaryDirectory() as directory:
            SaveMagnetic(result, Path(directory) / "Magnetic.txt")
            table = np.loadtxt(Path(directory) / "Magnetic.txt")
            self.assertEqual(table.shape, (2, 14))
            np.testing.assert_array_equal(table[:, -1], result.deltaT.ravel())

    def test_model_text_round_trip_and_invalid_connectivity(self):
        model = SimpleNamespace(
            cells=EllipsoidMesh(2, 2),
            density=1234.5678901234567,
            magnetization=np.array([1.2345678901234567, -2.3, 4.5]),
            susceptibility=np.diag([0.1, 0.2, 0.3]),
            remanence=np.array([1.0, 2.0, 3.0]),
            background=np.array([10000.0, 20000.0, 40000.0]),
        )
        with tempfile.TemporaryDirectory() as directory:
            SaveModel(model, directory)
            restored = LoadModel(directory)
            np.testing.assert_array_equal(restored.cells, model.cells)
            for name in [
                "density",
                "magnetization",
                "susceptibility",
                "remanence",
                "background",
            ]:
                expected = np.broadcast_to(
                    getattr(model, name), getattr(restored, name).shape
                )
                np.testing.assert_array_equal(getattr(restored, name), expected)
            table = np.loadtxt(Path(directory) / "ModelCells.txt")
            table[0, 1] = 0.5
            np.savetxt(Path(directory) / "ModelCells.txt", table)
            with self.assertRaises(ValueError):
                LoadModel(directory)

    def test_station_text_input_and_invalid_columns(self):
        with tempfile.TemporaryDirectory() as directory:
            fileName = Path(directory) / "Stations.txt"
            points = np.array([[10., 20., -30.], [40., 50., -60.]])
            np.savetxt(fileName, points, header="x_m y_m z_m")
            stations = LoadStations(fileName)
            np.testing.assert_array_equal(np.c_[stations.x,stations.y,stations.z], points)
            np.savetxt(fileName, points[:1])
            self.assertEqual(LoadStations(fileName).x.shape, (1,))
            for bad in [np.ones((2,2)), np.array([[1.,2.,np.nan]])]:
                np.savetxt(fileName,bad)
                with self.assertRaises(ValueError):
                    LoadStations(fileName)
