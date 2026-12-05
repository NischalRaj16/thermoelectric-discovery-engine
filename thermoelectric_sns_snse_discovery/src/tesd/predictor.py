"""Load the trained ML ensemble and the physics-constrained NN; predict with consensus.

Refuses models trained on the synthetic fixture unless allow_synthetic=True,
in which case every output row is stamped SYNTHETIC.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Optional

import pandas as pd

from .features import featurise_frame
from .screening import NearestNeighbourDomain, consensus

ML_FILE = "ml_transfer/ensemble.joblib"
NN_FILE = "dl_transfer_pinn/model.pt"
DEPLOY_FILE = "deploy.json"
META_FILE = "run_meta.json"
DOMAIN_FILE = "ml_transfer/domain.joblib"


class SyntheticModelError(RuntimeError):
    pass


class Predictor:
    def __init__(self, models_dir, allow_synthetic: bool = False, use_nn: Optional[bool] = None):
        self.dir = Path(models_dir)
        meta_p = self.dir / META_FILE
        if not meta_p.exists():
            raise FileNotFoundError(f"{meta_p} missing: train first (src/03_ml_transfer.py)")
        self.meta = json.loads(meta_p.read_text())
        self.synthetic = bool(self.meta.get("trained_on_synthetic", False))
        if self.synthetic and not allow_synthetic:
            raise SyntheticModelError(
                "these models were trained on the SYNTHETIC test fixture; their outputs are not "
                "predictions. Pass allow_synthetic=True (CLI: --allow-synthetic) only for testing.")
        # joblib/pickle executes code on load: only load artefacts this project trained
        # itself into models/ (they are gitignored, never downloaded).
        from .ml_transfer import MLEnsemble  # lazy: heavy imports
        import joblib
        self.ml = MLEnsemble.load(self.dir / ML_FILE)
        self.domain: Optional[NearestNeighbourDomain] = (
            joblib.load(self.dir / DOMAIN_FILE) if (self.dir / DOMAIN_FILE).exists() else None)
        self.nn = None
        if use_nn is None:  # deployment choice made on cross-validation, recorded in models/deploy.json
            dp = self.dir / DEPLOY_FILE
            use_nn = bool(json.loads(dp.read_text()).get("use_nn", True)) if dp.exists() else True
        if use_nn and (self.dir / NN_FILE).exists():
            from .pinn import PhysicsNN
            self.nn = PhysicsNN.load(self.dir / NN_FILE)
        # models trained with the KRICT DFT descriptors need the upstream table at run time
        from .dft_descriptors import DFT_FEATURES, load_table
        used = set(getattr(self.ml, "feature_names", []) or [])
        if self.nn is not None:
            used |= set(getattr(self.nn, "features", []) or [])
        if used & set(DFT_FEATURES) and load_table() is None:
            raise FileNotFoundError("these models use the KRICT DFT descriptors, but "
                                    "1_predicting_new_compositions/Results_Summary_Final.xlsx is missing")
        # every loaded model must agree on provenance
        flags = {"run_meta": self.synthetic,
                 "ensemble": bool(self.ml.meta.get("trained_on_synthetic", True))}
        if self.nn is not None:
            flags["nn"] = bool(self.nn.trained_on_synthetic)
        if any(flags.values()):
            self.synthetic = True
            if not allow_synthetic:
                raise SyntheticModelError(
                    f"synthetic or unknown provenance in {[k for k, v in flags.items() if v]}; "
                    "pass allow_synthetic=True (CLI: --allow-synthetic) only for testing")

    def per_model(self, frame: pd.DataFrame) -> Dict[str, pd.DataFrame]:
        X = featurise_frame(frame)
        out = self.ml.predict(X)
        if self.nn is not None:
            out["nn"] = self.nn.predict(X)
        return out

    def predict(self, frame: pd.DataFrame) -> pd.DataFrame:
        X = featurise_frame(frame)
        per = self.ml.predict(X)
        if self.nn is not None:
            per["nn"] = self.nn.predict(X)
        cons = consensus(per, frame["T_K"])
        if self.domain is not None:
            d = self.domain.distance(X)
            cons["nn_distance"] = d
            cons["ood_flag"] = d > self.domain.threshold
        cons["models"] = "+".join(per)
        cons["data_hash"] = self.meta.get("data_hash", "?")
        cons["provenance"] = "SYNTHETIC-FIXTURE (not a prediction)" if self.synthetic else "trained on experimental data"
        return cons
