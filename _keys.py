"""Keys file to overcome TorchScript constants bug."""

import sys

if sys.version_info[1] >= 8:
    from typing import Final
else:
    from typing_extensions import Final

from nequip.data import register_fields

# EDGE_ENERGY: Final[str] = "edge_energy"
# EDGE_FEATURES: Final[str] = "edge_features"
# EDGE_NONSCALAR_FEATURES: Final[str] = "edge_nonscalar_features"
# EDGE_HB_COEFF: Final[str] = "edge_hb_coeff"
# EDGE_SISJ: Final[str] = "edge_sisj"


# register_fields(
#     edge_fields=[
#         EDGE_ENERGY,
#         EDGE_FEATURES,
#         EDGE_NONSCALAR_FEATURES,
#         EDGE_HB_COEFF,
#         EDGE_SISJ,
#     ]
# )
