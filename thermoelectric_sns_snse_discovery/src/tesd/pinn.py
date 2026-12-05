"""Physics-constrained multi-task network with two-stage transfer (spec 7.2).

Not a PINN in the PDE sense: there is no differential-equation residual. The
physics enters as (1) a Wiedemann-Franz penalty, kappa_pred > L(S_pred) sigma_pred T,
and (2) a zT-identity loss on S^2 sigma T / kappa against measured zT.

Architecture: feature-attention gate (sigmoid weights per input) -> linear ->
residual MLP blocks (LayerNorm, GELU, dropout) -> three heads
(log10 sigma, S in uV/K, log10 kappa).
"""
from __future__ import annotations

import copy
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import List, Optional

import numpy as np
import pandas as pd
import torch
from torch import nn

TARGETS = ("log_sigma", "S_uV", "log_kappa")
SEED = 0  # arbitrary, for repeatability only


@dataclass
class NNConfig:
    hidden: int = 128
    n_blocks: int = 3
    dropout: float = 0.1
    lr_pretrain: float = 2e-3
    lr_finetune: float = 3e-4
    epochs_pretrain: int = 120
    epochs_finetune: int = 150
    batch: int = 256
    weight_decay: float = 1e-4
    lambda_wf: float = 1.0
    lambda_zt: float = 0.3
    wf_margin_log10: float = 0.0
    freeze_first_block: bool = True

    def fast(self) -> "NNConfig":
        c = copy.copy(self)
        c.epochs_pretrain, c.epochs_finetune, c.hidden = 3, 3, 32
        return c


class _Block(nn.Module):
    def __init__(self, h, p):
        super().__init__()
        self.net = nn.Sequential(nn.LayerNorm(h), nn.Linear(h, h), nn.GELU(), nn.Dropout(p), nn.Linear(h, h))

    def forward(self, x):
        return x + self.net(x)


class _Net(nn.Module):
    def __init__(self, n_in, cfg: NNConfig):
        super().__init__()
        self.gate = nn.Sequential(nn.Linear(n_in, max(16, n_in // 2)), nn.ReLU(),
                                  nn.Linear(max(16, n_in // 2), n_in), nn.Sigmoid())
        self.inp = nn.Linear(n_in, cfg.hidden)
        self.blocks = nn.ModuleList([_Block(cfg.hidden, cfg.dropout) for _ in range(cfg.n_blocks)])
        self.head = nn.Sequential(nn.LayerNorm(cfg.hidden), nn.Linear(cfg.hidden, 3))

    def forward(self, x):
        x = x * self.gate(x)
        h = self.inp(x)
        for b in self.blocks:
            h = b(h)
        return self.head(h)


def _lorenz_t(S_V_K):
    return (1.5 + torch.exp(-torch.abs(S_V_K) * 1e6 / 116.0)) * 1e-8


class PhysicsNN:
    def __init__(self, feature_names: List[str], cfg: Optional[NNConfig] = None):
        self.features = list(feature_names)
        self.cfg = cfg or NNConfig()
        torch.manual_seed(SEED)
        self.net = _Net(len(self.features), self.cfg)
        self.x_mu = self.x_sd = self.y_mu = self.y_sd = None
        self.history = {"pretrain": [], "finetune": []}
        self.trained_on_synthetic = True  # unknown provenance until a caller sets it

    # ----- scaling (statistics from the rows passed to pretrain only) -----
    def _set_scalers(self, X: pd.DataFrame, Y: pd.DataFrame):
        A = X[self.features].to_numpy(float)
        self.x_mu = np.nanmean(A, 0)
        sd = np.nanstd(A, 0)
        self.x_sd = np.where(sd > 1e-9, sd, 1.0)
        B = Y[list(TARGETS)].to_numpy(float)
        self.y_mu, self.y_sd = B.mean(0), np.where(B.std(0) > 1e-9, B.std(0), 1.0)

    def _x(self, X):
        A = (X[self.features].to_numpy(float) - self.x_mu) / self.x_sd
        return torch.tensor(np.nan_to_num(A), dtype=torch.float32)

    def _y(self, Y):
        return torch.tensor((Y[list(TARGETS)].to_numpy(float) - self.y_mu) / self.y_sd, dtype=torch.float32)

    def _phys(self, out_std):
        y = out_std * torch.tensor(self.y_sd, dtype=torch.float32) + torch.tensor(self.y_mu, dtype=torch.float32)
        return y[:, 0], y[:, 1], y[:, 2]  # log_sigma, S_uV, log_kappa

    def _loss(self, xb, yb, Tb, ztb):
        out = self.net(xb)
        mse = ((out - yb) ** 2).mean()
        log_sig, S_uV, log_k = self._phys(out)
        S = S_uV * 1e-6
        sigma = 10 ** log_sig
        log_ke = torch.log10(_lorenz_t(S) * sigma * Tb + 1e-12)
        wf = torch.relu(log_ke - log_k + self.cfg.wf_margin_log10) ** 2
        zt_pred = S ** 2 * sigma * Tb / (10 ** log_k)
        m = ztb > 1e-3
        zt_term = ((torch.log10(zt_pred[m] + 1e-6) - torch.log10(ztb[m])) ** 2).mean() if m.any() else 0.0
        return mse + self.cfg.lambda_wf * wf.mean() + self.cfg.lambda_zt * zt_term

    def _train(self, X, Y, zT, epochs, lr, stage):
        torch.manual_seed(SEED)
        xb_all, yb_all = self._x(X), self._y(Y)
        T_all = torch.tensor(X["T_K"].to_numpy(float), dtype=torch.float32)
        zt_all = torch.tensor(np.nan_to_num(np.asarray(zT, float)), dtype=torch.float32)
        params = [p for p in self.net.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(params, lr=lr, weight_decay=self.cfg.weight_decay)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))
        n = len(xb_all)
        g = torch.Generator().manual_seed(SEED)
        self.net.train()
        for ep in range(epochs):
            perm = torch.randperm(n, generator=g)
            tot = 0.0
            for i in range(0, n, self.cfg.batch):
                idx = perm[i:i + self.cfg.batch]
                loss = self._loss(xb_all[idx], yb_all[idx], T_all[idx], zt_all[idx])
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(params, 5.0)
                opt.step()
                tot += loss.item() * len(idx)
            sched.step()
            self.history[stage].append(tot / n)
        self.net.eval()

    def pretrain(self, X, Y, zT):
        """Stage 1: source rows. Also sets input/target scalers."""
        self._set_scalers(X, Y)
        self._train(X, Y, zT, self.cfg.epochs_pretrain, self.cfg.lr_pretrain, "pretrain")
        return self

    def finetune(self, X, Y, zT):
        """Stage 2: target rows; gate + first block frozen, lower learning rate."""
        for p in self.net.parameters():
            p.requires_grad = True
        if self.cfg.freeze_first_block:
            for mod in (self.net.gate, self.net.inp, self.net.blocks[0]):
                for p in mod.parameters():
                    p.requires_grad = False
        self._train(X, Y, zT, self.cfg.epochs_finetune, self.cfg.lr_finetune, "finetune")
        for p in self.net.parameters():
            p.requires_grad = True
        return self

    def clone(self) -> "PhysicsNN":
        return copy.deepcopy(self)

    @torch.no_grad()
    def predict(self, X: pd.DataFrame) -> pd.DataFrame:
        self.net.eval()
        out = self.net(self._x(X))
        y = out.numpy() * self.y_sd + self.y_mu
        return pd.DataFrame(y, columns=list(TARGETS), index=X.index)

    # ----- persistence: plain tensors/lists only, loaded with weights_only=True -----
    def save(self, path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save({"state": self.net.state_dict(), "features": self.features, "cfg": asdict(self.cfg),
                    "trained_on_synthetic": bool(self.trained_on_synthetic),
                    "x_mu": self.x_mu.tolist(), "x_sd": self.x_sd.tolist(),
                    "y_mu": self.y_mu.tolist(), "y_sd": self.y_sd.tolist()}, path)

    @staticmethod
    def load(path) -> "PhysicsNN":
        d = torch.load(path, weights_only=True)
        m = PhysicsNN(d["features"], NNConfig(**d["cfg"]))
        m.net.load_state_dict(d["state"])
        # artefacts saved before this flag existed carry no provenance: treat as unknown -> synthetic
        m.trained_on_synthetic = bool(d.get("trained_on_synthetic", True))
        m.x_mu, m.x_sd = np.array(d["x_mu"]), np.array(d["x_sd"])
        m.y_mu, m.y_sd = np.array(d["y_mu"]), np.array(d["y_sd"])
        m.net.eval()
        return m
