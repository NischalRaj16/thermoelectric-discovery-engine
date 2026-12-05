"""4-panel transport plot for one composition: sigma, S, kappa and zT against T, with the
consensus and each deployed model, so the model spread is visible."""
from __future__ import annotations

from pathlib import Path
from typing import Dict

import pandas as pd

from .screening import to_physical

PANELS = [("sigma_S_cm", "σ (S/cm)"), ("S_uV_K", "S (µV/K)"), ("kappa_W_mK", "κ (W/m·K)"), ("zT", "zT")]


def transport_figure(T, cons: pd.DataFrame, per_model: Dict[str, pd.DataFrame], title: str, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    phys = {m: to_physical(p, T) for m, p in per_model.items()}
    fig, axes = plt.subplots(2, 2, figsize=(9, 6.5), sharex=True)
    for ax, (col, label) in zip(axes.ravel(), PANELS):
        for m, ph in phys.items():
            ax.plot(T, ph[col], lw=1, alpha=.6, ls="--", label=m)
        ccol = "zT_mean" if col == "zT" else col
        ax.plot(T, cons[ccol], "k-o", ms=3, lw=2, label="consensus")
        if col == "zT":
            ax.fill_between(T, cons["zT_mean"] - cons["zT_std"], cons["zT_mean"] + cons["zT_std"],
                            color="k", alpha=.12, label="± model spread")
        ax.set_ylabel(label)
        ax.grid(alpha=.3)
    for ax in axes[1]:
        ax.set_xlabel("T (K)")
    axes[0, 0].legend(fontsize=7)
    prov = cons["provenance"].iloc[0] if "provenance" in cons else ""
    fig.suptitle(f"{title}\n{prov}", fontsize=10)
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path
