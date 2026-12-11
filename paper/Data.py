"""Read the numeric tables used by the manuscript figures.

Author: Tao Chen
Email: chentaosx@hotmail.com
"""
from pathlib import Path
import numpy as np

DATA = Path(__file__).resolve().parent / "data"
GKEY = ["potential_m2_s2", "gravity_mGal", "gradient_E"]
MKEY = ["potential_A", "field_nT", "gradient_nT_m"]
RESPONSE_FILES = {'GravityProfiles': (['sphere_reference_', 'sphere_p1_', 'sphere_p2_', 'tilted_ellipsoid_reference_', 'tilted_ellipsoid_p1_', 'tilted_ellipsoid_p2_', 'convex_gravity_reference_', 'convex_gravity_q4_', 'convex_gravity_q8_', 'concave_gravity_reference_', 'concave_gravity_q4_', 'concave_gravity_q8_'], False, False), 'MagneticProfiles': (['mag_ellipsoid_reference_', 'mag_ellipsoid_computed_', 'convex_magnetic_reference_', 'convex_magnetic_q4_', 'convex_magnetic_q8_', 'concave_magnetic_reference_', 'concave_magnetic_q4_', 'concave_magnetic_q8_'], True, False), 'GravityMaps': (['reference_', 'bodyfit_q11_', 'voxel_n36_f4_', 'check_q15_'], False, False), 'MagneticMaps': (['weak_induced_', 'weak_with_remanence_', 'strong_no_demag_', 'strong_self_demag_', 'anisotropic_no_demag_', 'anisotropic_self_demag_', 'combined_'], True, True), 'GravityCurvedResponses': (['sphere_reference_', 'sphere_n4_p1_', 'sphere_n4_p2_', 'sphere_n6_p1_', 'sphere_n6_p2_', 'sphere_n8_p1_', 'sphere_n8_p2_', 'tilted_ellipsoid_reference_', 'tilted_ellipsoid_n4_p1_', 'tilted_ellipsoid_n4_p2_', 'tilted_ellipsoid_n6_p1_', 'tilted_ellipsoid_n6_p2_', 'tilted_ellipsoid_n8_p1_', 'tilted_ellipsoid_n8_p2_'], False, False), 'MagneticEllipsoidResponses': (['reference_', 'n2_p1_', 'n2_p2_', 'n4_p1_', 'n4_p2_', 'n6_p1_', 'n6_p2_'], True, False), 'GravityNearFieldResponses': (['reference_'], False, False)}
SMOOTH_NAMES = ['sphere_p1_cells', 'sphere_p2_cells', 'tilted_ellipsoid_p1_cells', 'tilted_ellipsoid_p2_cells']
POLY_NAMES = ['irregular_convex_cells', 'concave_cells']
MAGNETIC_CASES = ['weak_induced', 'weak_with_remanence', 'strong_no_demag', 'strong_self_demag', 'anisotropic_no_demag', 'anisotropic_self_demag', 'combined']

def ReadTable(name):
    return np.loadtxt(DATA / (name + ".txt"), ndmin=2)

def ReadResponses(name):
    rows = ReadTable(name)
    names, magnetic, extra = RESPONSE_FILES[name]
    result = {}
    keys = MKEY if magnetic else GKEY
    for case, prefix in enumerate(names):
        r = rows[rows[:,0] == case]
        if not len(r):
            continue
        result["observations"] = r[:,1:4]
        result[prefix+keys[0]] = r[:,4]
        result[prefix+keys[1]] = r[:,5:8]
        result[prefix+keys[2]] = r[:,8:17].reshape(-1,3,3)
        if extra:
            for j,key in enumerate(["exact_nT","linear_nT","projection_error_nT"]):
                result[prefix+key] = r[:,17+j]
    return result

def ReadMeshes(name, names):
    rows = ReadTable(name)
    result = {}
    for case,key in enumerate(names):
        r = rows[rows[:,0] == case]
        n = int(r[:,2].max())+1
        result[key] = r[:,3:6].reshape(-1,n,3)
    return result

def LoadArrays(fileName):
    """Load the responses or mesh coordinates for one manuscript model."""
    name = Path(fileName).stem
    if name == "ResponseProfiles":
        return {**ReadResponses("GravityProfiles"), **ReadResponses("MagneticProfiles")}
    if name == "GravityCurved":
        return {**ReadMeshes("SmoothBodyMeshes", SMOOTH_NAMES), **ReadResponses("GravityCurvedResponses")}
    if name == "GravityPolyhedra":
        return ReadMeshes("PolyhedronMeshes", POLY_NAMES)
    if name == "GravityTerrainMaps":
        return ReadResponses("GravityMaps")
    if name == "GravityTerrain":
        r=ReadTable("GravityTerrainMesh"); surface=ReadTable("GravityTerrainSurface")
        return dict(cells=r[:,2:5].reshape(-1,8,3), region=r[::8,5].astype(int),
                    density=r[::8,6], xy=surface[:,:2], horizons=surface[:,2:].T,
                    triangles=ReadTable("GravityTerrainTriangles").astype(int),
                    observations=ReadTable("GravityTerrainStations"))
    if name == "MagneticEllipsoid":
        r=ReadTable("EllipsoidMagnetization")
        return dict(finest_centres=r[:,:3],finest_M=r[:,3:6],reference_M=r[0,6:9],
                    **ReadResponses("MagneticEllipsoidResponses"))
    if name == "MagneticTerrain":
        result=ReadResponses("MagneticMaps")
        result["observations_m"]=result.pop("observations")
        r=ReadTable("MagneticTerrainMesh")
        result.update(cells=r[:,2:5].reshape(-1,8,3),region=r[::8,5].astype(int),
                      nodes=ReadTable("MagneticTerrainNodes").reshape(9,9,9,3))
        r=ReadTable("TerrainMagnetization")
        for i,case in enumerate(MAGNETIC_CASES):
            result[case+"_M_A_m"]=r[r[:,0]==i,2:5]
        return result
    raise ValueError(f"Unknown manuscript dataset: {name}")

def ErrorValues(row, start=0, magnetic=False):
    keys=MKEY if magnetic else GKEY
    return {key:dict(relative_l2=row[start+i]) for i,key in enumerate(keys)}

def LoadRecords(fileName):
    """Arrange numeric convergence rows for the plotting functions."""
    name=Path(fileName).stem
    if name == "GravityCurvedStatistics":
        rows=[dict(shape=["sphere","tilted_ellipsoid"][int(r[0])], n=int(r[1]),
                   degree=int(r[2]),cells=int(r[3]),order=int(r[4]),errors=ErrorValues(r,5))
              for r in ReadTable("GravityConvergence")]
        controls=[dict(order=r[0],rejected=bool(r[1]),quality=dict(max_sampled_jacobian_condition=r[2]),
                       integration_difference=dict(gradient_E=dict(relative_l2=r[3])))
                  for r in ReadTable("MappingControls")]
        return dict(refinement=rows,controls=controls)
    if name == "GravityPolyhedraStatistics":
        rows=[dict(shape=["irregular_convex","concave"][int(r[0])],refinement=r[1],order=r[2],errors=ErrorValues(r,3))
              for r in ReadTable("GravityIntegration")]
        distortion=[dict(amplitude=r[0],order=r[1],rejected=bool(r[2]),errors=ErrorValues(r,3))
                    for r in ReadTable("InteriorDistortion")]
        return dict(integration=rows,distortion=distortion)
    if name == "GravityNearFieldStatistics":
        r=ReadTable("NearFieldIntegration");orders=np.unique(r[r[:,0]>0,0])
        return dict(distances_m=r[r[:,0]==orders[0],1],fixed_order=[dict(order=q,
                    max_tensor_error_by_distance_E=r[r[:,0]==q,2]) for q in orders])
    if name == "AdaptiveGravityStatistics":
        r=ReadTable("NearFieldIntegration")
        return dict(errors=dict(gradient_E=dict(max_absolute=r[r[:,0]==0,2][0])))
    if name == "MagneticEllipsoidStatistics":
        rows=[dict(n=int(r[0]),degree=int(r[1]),cells=int(r[2]),errors=ErrorValues(r,3,True),
                   prescribed_M_errors=ErrorValues(r,6,True),M_volume_rms_relative=r[9],
                   mean_M_relative=r[10],surface_8_12_M_relative=r[11],quadrature_7_11=ErrorValues(r,12,True))
              for r in ReadTable("MagneticConvergence")]
        return dict(rows=rows,chi_N_commutator_norm=ReadTable("EllipsoidMaterial")[0,0])
    if name == "MagneticPolyhedraStatistics":
        return dict(rows=[dict(shape=["convex","concave"][int(r[0])],order=r[1],errors=ErrorValues(r,2,True))
                          for r in ReadTable("MagneticIntegration")])
    if name == "PerformanceStatistics":
        rows=[]
        for r in ReadTable("Performance"):
            row=dict(group=["terrain","external","demag"][int(r[0])],
                     method=["bodyfit","voxel"][int(r[1])] if r[1]>=0 else "",
                     physics=["gravity","magnetic"][int(r[2])] if r[2]>=0 else "",
                     order=r[3],n=r[4],cells=r[5],fractions=r[6],nobs_axis=r[7],
                     total_setup_plus_median_seconds=r[8],median_seconds=r[9],peak_rss_mb=r[10],
                     operator_mb=r[11],evaluation_seconds=r[12:15],errors=ErrorValues(r,15))
            for key in ["order","n","cells","fractions","nobs_axis"]:
                if np.isfinite(row[key]): row[key]=int(row[key])
            rows.append(row)
        return dict(rows=rows)
    raise ValueError(f"Unknown convergence table: {name}")
