"""RUNMAGNETICCOUPLING includes susceptibility, remanence and demagnetization.

Edit the input section and run this file. Output: output/MagneticCoupling.txt.
Author: Tao Chen
Email: chentaosx@hotmail.com
"""

from pathlib import Path
from types import SimpleNamespace
import numpy as np
from scipy.spatial.transform import Rotation
from bodyfitpf import (EllipsoidMesh, SusceptibilityTensor,
                      Mag3DMagnetizationInCCS, Mag3DFwdInCCS)
from bodyfitpf.FileIO import LoadModel, LoadStations, SaveMagnetic

# %% Input: shape and magnetic properties
modelType = "ellipsoid"  # "ellipsoid" or "file"
numOfIntervals = 2
geometryDegree = 2
semiAxes = [125.0, 80.0, 48.0]  # m
centre = [0.0, 0.0, 180.0]  # x/north, y/east, z/down, in m
shapeAngles = [23.0, 31.0, 17.0]  # Active extrinsic xyz rotations, degrees
principalSusceptibility = [0.3, 1.2, 2.1]  # Equal entries give isotropic susceptibility.
materialAngles = [20.0, 35.0, -25.0]  # Material axes, degrees
remanence = [12.0, -18.0, 6.0]  # A/m; use [0, 0, 0] for induced magnetization only.
background = np.array([22500.0, 7500.0, 44017.042154])  # nT
includeDemag = True  # False omits self and mutual demagnetization.

# %% Input: numerical controls and stations
gaussOrder = 7
surfaceOrder = 8
relativeTolerance = 1e-10
stationType = "profile"  # "profile" or "file"
x = np.linspace(-300.0, 300.0, 61)  # m
y = 17.0  # m
z = -60.0  # m
rootDir = Path(__file__).resolve().parent
inputDir = rootDir / "input"
outputFile = rootDir / "output" / "MagneticCoupling.txt"


def RunMagneticCoupling():
    """Solve cell magnetization, evaluate the exterior field, and save one table."""
    if modelType == "file":
        model = LoadModel(inputDir)
    elif modelType == "ellipsoid":
        rotation = Rotation.from_euler("xyz", shapeAngles, degrees=True).as_matrix()
        model = SimpleNamespace(
            cells=EllipsoidMesh(numOfIntervals, geometryDegree, axes=semiAxes,
                                centre=centre, rotation=rotation),
            susceptibility=SusceptibilityTensor(principalSusceptibility, materialAngles),
            remanence=np.asarray(remanence), background=background)
    else:
        raise ValueError("RunMagneticCoupling: unknown modelType.")
    if stationType == "file":
        obs = LoadStations(inputDir / "Stations.txt")
    elif stationType == "profile":
        obs = SimpleNamespace(x=x, y=y, z=z)
    else:
        raise ValueError("RunMagneticCoupling: unknown stationType.")
    model, _ = Mag3DMagnetizationInCCS(model, includeDemag=includeDemag,
                                     order=surfaceOrder, rtol=relativeTolerance)
    obs = Mag3DFwdInCCS(model, obs, order=gaussOrder, background=background)
    SaveMagnetic(obs, outputFile, fmt="%.10e")
    print(f"Saved {outputFile}")
    return model, obs


if __name__ == "__main__":
    RunMagneticCoupling()
