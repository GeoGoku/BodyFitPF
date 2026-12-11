"""RUNGRAVITY calculates gravity potential, gravity and its gradient tensor.

Edit the input section and run this file. Output: output/Gravity.txt.
Author: Tao Chen
Email: chentaosx@hotmail.com
"""

from pathlib import Path
from types import SimpleNamespace
import numpy as np
from bodyfitpf import EllipsoidMesh, TerrainMesh, Grav3DFwdInCCS
from bodyfitpf.FileIO import LoadModel, LoadStations, SaveGravity

# %% Input: model and integration
modelType = "sphere"  # "sphere", "terrain", or "file"
numOfIntervals = 3
geometryDegree = 2  # Q1 = 1, Q2 = 2; the terrain example uses Q1.
gaussOrder = 7
radius = 100.0  # m
centre = [0.0, 0.0, 180.0]  # x/north, y/east, z/down, in m
density = 2000.0  # Density contrast, kg/m^3
regionDensity = [350.0, -120.0, 1600.0, 220.0]  # Terrain regions, kg/m^3

# %% Input: stations and files
stationType = "profile"  # "profile" or "file"
x = np.linspace(-350.0, 350.0, 81)  # m
y = 17.0  # m
z = -120.0  # m; stations must be outside the source cells.
rootDir = Path(__file__).resolve().parent
inputDir = rootDir / "input"
outputFile = rootDir / "output" / "Gravity.txt"


def RunGravity():
    """Build/read the model, evaluate the field, and save one response table."""
    if modelType == "file":
        model = LoadModel(inputDir)
    elif modelType == "sphere":
        model = SimpleNamespace(cells=EllipsoidMesh(numOfIntervals, geometryDegree,
                                axes=[radius]*3, centre=centre), density=density)
    elif modelType == "terrain":
        _, cells, region, _ = TerrainMesh(max(4, numOfIntervals))
        model = SimpleNamespace(cells=cells, density=np.asarray(regionDensity)[region])
    else:
        raise ValueError("RunGravity: unknown modelType.")
    if stationType == "file":
        obs = LoadStations(inputDir / "Stations.txt")
    elif stationType == "profile":
        obs = SimpleNamespace(x=x, y=y, z=z)
    else:
        raise ValueError("RunGravity: unknown stationType.")
    obs = Grav3DFwdInCCS(model, obs, order=gaussOrder)
    SaveGravity(obs, outputFile, fmt="%.10e")
    print(f"Saved {outputFile}")
    return model, obs


if __name__ == "__main__":
    RunGravity()
