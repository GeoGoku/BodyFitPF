# Manuscript data

`data/` contains ordinary numeric TXT tables. The first line gives column names
and units. A `case` or `shape` column distinguishes models; its codes are listed
in the comment immediately below the column names. Relative errors are fractions.
NaN denotes a quantity that does not apply to a row.

| Tables | Content |
|---|---|
| GravityProfiles, MagneticProfiles | Coordinates and full responses along the 121-station profile |
| GravityMaps, MagneticMaps | Coordinates and full responses on the terrain-following surveys |
| GravityCurvedResponses, MagneticEllipsoidResponses | Smooth-body responses at 49 stations |
| GravityNearFieldResponses | Reference responses at stations close to the source |
| SmoothBodyMeshes, PolyhedronMeshes | Physical coordinates of cell nodes |
| GravityTerrainMesh, Surface, Triangles, Stations | Gravity terrain geometry and stations |
| MagneticTerrainMesh, Nodes | Magnetic terrain geometry |
| TerrainMagnetization, EllipsoidMagnetization | Cell magnetization and the ellipsoid reference |
| GravityConvergence, MagneticConvergence | Errors at different geometric orders and cell counts |
| GravityIntegration, MagneticIntegration, NearFieldIntegration | Integration-order comparisons |
| MappingControls, InteriorDistortion | Mesh-parameter comparisons |
| EllipsoidMaterial | Susceptibility/shape tensor noncommutativity check |
| Performance | Recorded run times, memory and response errors |

`Data.py` reads these tables for `PlotPaperFigures.py`. Data are stored at full
float64 precision to preserve the small residuals shown in the manuscript.
