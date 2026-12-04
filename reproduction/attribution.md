## Attack Methods and References

The paper uses the implementations in [run/attacks](../run/attacks). The method names below follow Table 1.

- HDA is the high-degree adaptive baseline. [Implementation](../run/attacks/hda.py).
- CI uses the Collective Influence algorithm. [zhfkt/ComplexCi](https://github.com/zhfkt/ComplexCi).
- EI uses Explosive Immunization. [pclus/explosive-immunization](https://github.com/pclus/explosive-immunization).
- CoreHD is the 2-core-based high-degree method. [hcmidt/corehd](https://github.com/hcmidt/corehd).
- FINDER uses the pretrained model and native extensions in the [bundled source directory](../run/vendor/FINDER_ND). [FFrankyy/FINDER](https://github.com/FFrankyy/FINDER).
- DomiRank uses a fixed order within each removal sequence. [DomiRank Centrality reveals structural fragility of complex networks via node dominance](https://doi.org/10.1038/s41467-023-44257-0).
- SRA applies the local degree and neighbor-degree formula from Zheng et al. to the residual graph. [Discovering network resilience formulas with symbolized reinforcement learning](https://doi.org/10.1038/s41467-026-78269-3).

Please also check the licenses and citation requirements of the referenced
upstream repositories before redistribution.
