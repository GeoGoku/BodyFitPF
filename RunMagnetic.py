"""RUNMAGNETIC calculates the field of prescribed magnetization.

Edit the input section and run this file. Output: output/Magnetic.txt.
Author: Tao Chen
Email: chentaosx@hotmail.com
"""

from pathlib import Path
from types import SimpleNamespace
import numpy as np
from bodyfitpf import EllipsoidMesh, TerrainMesh, Mag3DFwdInCCS
from bodyfitpf.FileIO import LoadModel, LoadStations, SaveMagnetic

# %% Input: model and integration
modelType = "sphere"  # "sphere", "terrain", or "file"
numOfIntervals = 3
geometryDegree = 2
gaussOrder = 7
radius = 100.0  # m
centre = [0.0, 0.0, 180.0]  # x/north, y/east, z/down, in m
magnetization = np.array([12.0, -7.0, 18.0])  # Mx, My, Mz, in A/m
regionScale = np.array([0.05, 0.1, 1.0, 0.15])  # Terrain magnetization factors
background = np.array([22500.0, 7500.0, 44017.042154])  # B0x, B0y, B0z, in nT

# %% Input: stations and files
stationType = "profile"  # "profile" or "file"
x = np.linspace(-350.0, 350.0, 81)  # m
y = 17.0  # m
z = -120.0  # m
rootDir = Path(__file__).resolve().parent
inputDir = rootDir / "input"
outputFile = rootDir / "output" / "Magnetic.txt"


def RunMagnetic():
    """Read/build the magnetized model and save the response at each station."""
    if modelType == "file":
        model = LoadModel(inputDir)
    elif modelType == "sphere":
        model = SimpleNamespace(cells=EllipsoidMesh(numOfIntervals, geometryDegree,
                                axes=[radius]*3, centre=centre), magnetization=magnetization)
    elif modelType == "terrain":
        _, cells, region, _ = TerrainMesh(max(4, numOfIntervals))
        model = SimpleNamespace(cells=cells, magnetization=regionScale[region, None]*magnetization)
    else:
        raise ValueError("RunMagnetic: unknown modelType.")
    if stationType == "file":
        obs = LoadStations(inputDir / "Stations.txt")
    elif stationType == "profile":
        obs = SimpleNamespace(x=x, y=y, z=z)
    else:
        raise ValueError("RunMagnetic: unknown stationType.")
    obs = Mag3DFwdInCCS(model, obs, order=gaussOrder, background=background)
    SaveMagnetic(obs, outputFile, fmt="%.10e")
    print(f"Saved {outputFile}")
    return model, obs


if __name__ == "__main__":
    RunMagnetic()
