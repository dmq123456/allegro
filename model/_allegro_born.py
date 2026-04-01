from typing import Optional
import logging

from e3nn import o3
from e3nn.io import CartesianTensor

from nequip.data import AtomicDataDict, AtomicDataset

from nequip.nn import SequentialGraphNetwork, AtomwiseReduce, PerSpeciesScaleShift
from nequip.nn.radial_basis import BesselBasis

from nequip.nn.embedding import (
    OneHotAtomEncoding,
    SphericalHarmonicEdgeAttrs,
    RadialBasisEdgeEncoding,
)

from allegro.nn import (
    NormalizedBasis,
    EdgewiseEnergySum,
    EdgewiseReduce,
    Allegro_born_Module,
    ScalarMLP,
)

from nequip.model import builder_utils


def Allegro_born(config, initialize: bool, dataset: Optional[AtomicDataset] = None):
    logging.debug("Building Allegro model...")

    # Handle avg num neighbors auto
    builder_utils.add_avg_num_neighbors(
        config=config, initialize=initialize, dataset=dataset
    )

    # Handle simple irreps
    if "l_max" in config:
        l_max = int(config["l_max"])
        assert l_max >= 2, "l_max must be at least 2 for BEC & piezo"
        parity_setting = config["parity"]
        assert parity_setting in ("o3_full", "o3_restricted", "so3")
        irreps_edge_sh = repr(
            o3.Irreps.spherical_harmonics(
                l_max, p=(1 if parity_setting == "so3" else -1)
            )
        )
        nonscalars_include_parity = parity_setting == "o3_full"
        # check consistant
        assert config.get("irreps_edge_sh", irreps_edge_sh) == irreps_edge_sh
        assert (
            config.get("nonscalars_include_parity", nonscalars_include_parity)
            == nonscalars_include_parity
        )
        config["irreps_edge_sh"] = irreps_edge_sh
        config["nonscalars_include_parity"] = nonscalars_include_parity
    born_scale_list = config.get("born_scale_list", 1.0)
    born_scale_trainable = config.get("born_scale_trainable", True)

    layers = {
        # -- Encode --
        # Get various edge invariants
        "one_hot": OneHotAtomEncoding,
        "radial_basis": (
            RadialBasisEdgeEncoding,
            dict(
                basis=(
                    NormalizedBasis
                    if config.get("normalize_basis", True)
                    else BesselBasis
                ),
                out_field=AtomicDataDict.EDGE_EMBEDDING_KEY,
            ),
        ),
        # Get edge nonscalars
        "spharm": SphericalHarmonicEdgeAttrs,
        # The core allegro model:
        "allegro": (
            Allegro_born_Module,
            dict(
                field=AtomicDataDict.EDGE_ATTRS_KEY,  # initial input is the edge SH
                edge_invariant_field=AtomicDataDict.EDGE_EMBEDDING_KEY,
                node_invariant_field=AtomicDataDict.NODE_ATTRS_KEY,
                output_nonscalar=True,
                output_nonscalar_irreps="ij=ij",
                latent_out_nonscalar_field=AtomicDataDict.BORN_EFFECTIVE_CHARGE_KEY,
                output_nonscalar_2=True,
                output_nonscalar_2_field=AtomicDataDict.PIEZOELECTRIC_KEY, # edge piezo
                output_nonscalar_2_irreps="ijk=ikj",
            ),
        ),
        # Process Born Effective Charge
        "edge_born_sum": (
            EdgewiseReduce,
            dict(
                field=AtomicDataDict.BORN_EFFECTIVE_CHARGE_KEY,
                out_field=AtomicDataDict.BORN_EFFECTIVE_CHARGE_KEY,
                normalize_edge_reduce=True,
                reduce="sum",
            ),
        ),
        "born_scale": (
            PerSpeciesScaleShift,
            dict(
                field=AtomicDataDict.BORN_EFFECTIVE_CHARGE_KEY,
                out_field=AtomicDataDict.BORN_EFFECTIVE_CHARGE_KEY,
                shifts=0.0,
                shifts_trainable=False,
                scales=born_scale_list,  # Only use scale without shift to remain the symmetry.
                scales_trainable=born_scale_trainable,
                arguments_in_dataset_units=False,
            ),
        ),
        # Sum system born, should be zero:
        "total_born_sum": (
            AtomwiseReduce,
            dict(
                reduce="mean",
                field=AtomicDataDict.BORN_EFFECTIVE_CHARGE_KEY,
                out_field=AtomicDataDict.TOTAL_BORN_EFFECTIVE_CHARGE_KEY,
            ),
        ),
        # Process piezo
        "edge_piezo_sum": (
            EdgewiseReduce,
            dict(
                field=AtomicDataDict.PIEZOELECTRIC_KEY,
                out_field=AtomicDataDict.PIEZOELECTRIC_KEY,
                normalize_edge_reduce=True,
                reduce="sum",
            ),
        ),
        # TODO: Include piezo fix in atomic virial
        # Sum system piezo in units of e*A (should be applied to virial fix)
        "total_piezo_sum": (
            AtomwiseReduce,
            dict(
                reduce="sum",
                field=AtomicDataDict.PIEZOELECTRIC_KEY,
                out_field=AtomicDataDict.PIEZOELECTRIC_KEY,
            ),
        ),
        # Sum edgewise energies -> per-atom energies:
        "edge_eng": (
            ScalarMLP,
            dict(
                field=AtomicDataDict.EDGE_FEATURES_KEY,
                out_field=AtomicDataDict.EDGE_ENERGY_KEY,
                mlp_output_dimension=1,
            ),
        ),
        # Sum edgewise energies -> per-atom energies:
        "edge_eng_sum": EdgewiseEnergySum,
        # Sum system energy:
        "total_energy_sum": (
            AtomwiseReduce,
            dict(
                reduce="sum",
                field=AtomicDataDict.PER_ATOM_ENERGY_KEY,
                out_field=AtomicDataDict.TOTAL_ENERGY_KEY,
            ),
        ),
    }

    model = SequentialGraphNetwork.from_parameters(shared_params=config, layers=layers)

    return model
