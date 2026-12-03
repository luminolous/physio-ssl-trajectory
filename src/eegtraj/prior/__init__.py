"""Prior-work reproductions that follow the contributor code contract (Experiment 3b; contributor-jobs.md).

``eegtraj.prior.registry.REGISTRY`` maps a key to a module; ``eegtraj.prior.runner.run`` runs it over the LOSO folds;
``eegtraj.prior.adapter`` hands the data over in the contract format. Modules are imported on demand.
"""

from eegtraj.prior.registry import REGISTRY, check_contract, load

__all__ = ["REGISTRY", "check_contract", "load"]
