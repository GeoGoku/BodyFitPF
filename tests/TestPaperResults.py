"""Verify archived paper results and selected fields recomputed by the new package.

Author: Tao Chen
Email: chentaosx@hotmail.com
"""

from pathlib import Path
import unittest
import numpy as np
from paper.Data import LoadArrays, LoadRecords
from bodyfitpf.Magnetic import CalcMagnetic
from bodyfitpf.Gravity import CalcGravity
from tests.Models import TerrainModel

dataDir = Path(__file__).resolve().parents[1] / "paper" / "data"


class PaperResultsTests(unittest.TestCase):
    def test_combined_magnetic_terrain_recalculation(self):
        data = LoadArrays(dataDir / "MagneticTerrain.txt")
        selected = np.array([0, 115, 264, 402, 528])
        result = CalcMagnetic(
            data["observations_m"][selected], data["cells"], data["combined_M_A_m"], 11
        )
        for key, value in result.items():
            reference = data["combined_" + key][selected]
            relative = np.linalg.norm(value - reference) / np.linalg.norm(reference)
            self.assertLess(relative, 2e-12)

    def test_dense_gravity_terrain_recalculation(self):
        data = LoadArrays(dataDir / "GravityTerrainMaps.txt")
        self.assertEqual(data["observations"].shape, (1681, 3))
        model = TerrainModel()
        cells, region = model.Mesh(layers=1)
        selected = np.array([0, 413, 840, 1267, 1680])
        result = CalcGravity(
            data["observations"][selected], cells, model.densities[region], 11
        )
        for key, value in result.items():
            reference = data["bodyfit_q11_" + key][selected]
            relative = np.linalg.norm(value - reference) / np.linalg.norm(reference)
            self.assertLess(relative, 2e-12)

    def test_paper_convergence_and_independent_references(self):
        ellipsoid = LoadRecords(dataDir / "MagneticEllipsoidStatistics.txt")
        self.assertGreater(ellipsoid["chi_N_commutator_norm"], 0.01)
        fine = next(
            row for row in ellipsoid["rows"] if row["n"] == 6 and row["degree"] == 2
        )
        self.assertLess(
            max(value["relative_l2"] for value in fine["errors"].values()), 5e-4
        )
        self.assertLess(
            max(value["relative_l2"] for value in fine["quadrature_7_11"].values()),
            1e-8,
        )
        self.assertLess(fine["surface_8_12_M_relative"], 1e-6)
        polyhedra = LoadRecords(dataDir / "MagneticPolyhedraStatistics.txt")
        for row in polyhedra["rows"]:
            if row["order"] == 8:
                self.assertLess(
                    max(value["relative_l2"] for value in row["errors"].values()), 1e-9
                )
        dense = LoadArrays(dataDir / "GravityTerrainMaps.txt")
        relative = np.linalg.norm(dense["bodyfit_q11_gradient_E"] - dense["reference_gradient_E"]) / np.linalg.norm(dense["reference_gradient_E"])
        self.assertLess(relative, 1e-4)

    def test_archived_performance_and_profiles(self):
        performance = LoadRecords(dataDir / "PerformanceStatistics.txt")
        self.assertEqual(len(performance["rows"]), 27)
        for row in performance["rows"]:
            self.assertEqual(len(row["evaluation_seconds"]), 3)
            self.assertGreater(min(row["evaluation_seconds"]), 0)
            self.assertGreater(row["peak_rss_mb"], 0)
        profiles = LoadArrays(dataDir / "ResponseProfiles.txt")
        self.assertEqual(profiles["observations"].shape, (121,3))
        self.assertTrue(all(np.isfinite(v).all() for v in profiles.values()))
        for body in ["sphere", "tilted_ellipsoid"]:
            reference = profiles[body+"_reference_gradient_E"]
            q1 = np.linalg.norm(profiles[body+"_p1_gradient_E"]-reference)
            q2 = np.linalg.norm(profiles[body+"_p2_gradient_E"]-reference)
            self.assertLess(q2, q1/100)
