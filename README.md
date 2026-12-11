# BodyFitPF v1.0.0

Three-dimensional gravity and magnetic forward modeling on body-fitted meshes.
The program calculates potential, vector fields, gradient tensors and the exact
magnetic total field anomaly. Magnetic calculations can include susceptibility
anisotropy, remanent magnetization and self-demagnetization.

Author: Tao Chen  
Email: chentaosx@hotmail.com

## 1. Start here

Python 3.10 or later is required. Install the dependencies once:

```text
python -m pip install -r requirements.txt
```

Open a run file, edit its input section, and press Run in your Python editor.
The supplied settings run immediately. The same files can be run from a terminal:

| File | Calculation | Output |
|---|---|---|
| `RunGravity.py` | Gravity potential, vector and gradient | `output/Gravity.txt` |
| `RunMagnetic.py` | Field of prescribed magnetization | `output/Magnetic.txt` |
| `RunMagneticCoupling.py` | Susceptibility, remanence and optional demagnetization | `output/MagneticCoupling.txt` |

```text
python RunGravity.py
python RunMagnetic.py
python RunMagneticCoupling.py
```

Each program writes one TXT file. Re-running replaces that output file.

## 2. Set the inputs

The coordinate system is **x north, y east, z down**, with distances in metres.
Density is a contrast in kg/m^3; magnetization and remanence are in A/m;
susceptibility is dimensionless SI; the background magnetic field is in nT.

- `modelType = "sphere"` or `"ellipsoid"`: set the centre, size and properties
  at the top of the run file. `numOfIntervals` sets mesh resolution and
  `geometryDegree` selects Q1 (8 nodes) or Q2 (27 nodes).
- `modelType = "terrain"`: runs the supplied terrain example in the gravity
  and prescribed-magnetization programs. Its four regional properties are
  specified by `regionDensity` or `regionScale`.
- `modelType = "file"`: reads the mesh and properties from `input/`.
- `stationType = "profile"`: uses the x, y and z arrays in the run file.
  Scalars are broadcast; these arrays can also describe a regular survey grid.
- `stationType = "file"`: reads three columns from `input/Stations.txt`.

The four supplied input files form a complete example of the file-based input:

| File | Columns |
|---|---|
| `Stations.txt` | x, y, z |
| `ModelNodes.txt` | node ID, x, y, z |
| `ModelCells.txt` | cell ID, 8 or 27 node IDs |
| `ModelProperties.txt` | cell ID and physical properties, with names and units in the first line |

Node and cell IDs start at zero and are consecutive. The cell node order is
given by `SIGNS` (Q1) and `Q2_POINTS` (Q2) in `bodyfitpf/Mesh.py`.
`SaveModel(model, folder)` writes these three model files for an existing model.
The supplied properties include density, prescribed magnetization,
susceptibility, remanence and background field; each calculation uses the
columns it needs. For file input, edit these properties in the TXT file.
In magnetic programs, `background` in the run file is the field at the stations;
the `backgroundX/Y/Z` columns are the field in the source cells.

In `RunMagneticCoupling.py`, set all three principal susceptibilities equal for
an isotropic material. Set remanence to `[0, 0, 0]` to omit remanence. Set
`includeDemag = False` to omit demagnetization. The combined case uses all three.

## 3. Read the output

TXT files contain one header followed by numeric rows. Each row is one station.
They can be opened directly or read with `numpy.loadtxt` or MATLAB `readmatrix`.

- **Gravity:** x, y, z, U, gx, gy, gz, Txx, Txy, Txz, Tyy, Tyz, Tzz.
  Units are m, m^2/s^2, mGal and E, respectively; 1 E = 1e-9 s^-2.
- **Magnetic:** x, y, z, phi, Bx, By, Bz, Cxx, Cxy, Cxz, Cyy, Cyz, Czz, DeltaT.
  Units are m, A, nT, nT/m and nT. DeltaT is the exact total field anomaly.

The run files write 11 significant digits. The calculated arrays retain full
floating-point precision; change `fmt` in the final save call if needed.

## 4. Use the functions in your own program

| Function | Use |
|---|---|
| `EllipsoidMesh`, `TerrainMesh` | Construct the supplied body-fitted meshes |
| `Grav3DFwdInCCS` | Calculate all gravity quantities |
| `Mag3DFwdInCCS` | Calculate all magnetic quantities from magnetization |
| `SusceptibilityTensor` | Rotate principal susceptibilities to physical coordinates |
| `Mag3DMagnetizationInCCS` | Calculate cell magnetization |
| `LoadModel`, `LoadStations` | Read TXT inputs |
| `SaveGravity`, `SaveMagnetic` | Write response tables |

The three run files show the complete calling sequence. `gaussOrder` controls
volume integration; `surfaceOrder` controls magnetic surface integration.
Stations must lie outside active source cells. Cell properties are constant
within each cell. The magnetic constitutive relation is linear, and the
demagnetization matrix uses storage proportional to the square of cell count.

## 5. Paper figures and numerical checks

Run `PlotPaperFigures.py` to draw the manuscript figures from the numeric tables
in `paper/data/`. Set `figureNumbers` to `"all"` or a list such as `[1, 13, "A1"]`.
PNG/PDF figures and the gravity convergence table are written to `figures/`.
This optional script redraws the archived results; the three run files above
perform new forward calculations.

`RunTests.py` runs the independent numerical checks and prints its report in the
console. These checks are optional for normal use.

## 6. License

MIT license; see `LICENSE`.
