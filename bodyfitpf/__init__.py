"""BodyFitPF: body-fitted potential-field forward modeling.

Author: Tao Chen
Email: chentaosx@hotmail.com
"""

__version__ = "1.0.0"

from .Gravity import Grav3DFwdInCCS
from .Magnetic import Mag3DFwdInCCS
from .Magnetization import Mag3DMagnetizationInCCS, SusceptibilityTensor
from .Mesh import EllipsoidMesh, TerrainMesh
