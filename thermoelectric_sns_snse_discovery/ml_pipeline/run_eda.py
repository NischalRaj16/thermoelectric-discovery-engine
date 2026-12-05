"""Steps 1-2 (inspection + EDA) on the merged, harmonised dataset. Read-only on raw data."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src")); sys.path.insert(0, str(HERE))
import guard
from tesd.data_pipeline import build_dataset, trainable_mask

root = HERE.parent
df, rep = build_dataset(root/"data/raw/sysTEm_raw/sysTEm_raw/sysTEm_dataset.xlsx",
                        root/"data/raw/ESTM_Dataset/estm_clean_4830.csv",
                        root/"config/crystallinity_overrides.csv")
(root/"data/processed").mkdir(parents=True, exist_ok=True)
df.to_csv(root/"data/processed/merged_dataset.csv", index=False)
(HERE/"data_report.json").write_text(json.dumps(rep, indent=2, default=str))
view = df.assign(sigma_S_cm=df.sigma_S_m/100, S_uV_K=df.S_V_K*1e6)[
    ["comp_key","host","is_target_family","T_K","sigma_S_cm","S_uV_K","kappa_W_mK","zT_calc",
     "is_single_crystal","formula_type","wf_violation","source"]]
guard.profile(view, target="zT_calc", group_col="comp_key", state_dir=HERE)
guard.eda_figures(view, target="zT_calc", state_dir=HERE)

plt = guard._plt()
tm = trainable_mask(df); tgt = df.is_target_family & tm
t = df[tgt]
f, axes = plt.subplots(1, 3, figsize=(14, 4))
for ax, (col, lab, sc) in zip(axes, [("sigma_S_m","sigma [S/cm]",1/100),("S_V_K","S [uV/K]",1e6),("kappa_W_mK","kappa [W/mK]",1)]):
    for h, g in t.groupby("host"):
        ax.scatter(g.T_K, g[col]*sc, s=10, label=h)
    ax.set_xlabel("T [K]"); ax.set_ylabel(lab)
axes[0].set_yscale("log"); axes[0].legend()
guard.fig(2, "target_family_transport_vs_T", f,
    f"Measured sigma, S and kappa vs T for the {len(t)} trainable SnS/SnSe rows ({t.comp_key.nunique()} compositions, "
    f"{t.doi.nunique()} papers). SnS has only {int((t.host=='SnS').sum())} rows, so SnS predictions lean on transfer from SnSe and the wider dataset.",
    state_dir=HERE)

from tesd.features import site_features
import json as js
sf = pd.DataFrame([site_features(js.loads(c)) for c in t.composition_json], index=t.index)
cls = (sf[["x_p","x_n"]].sum(axis=1)>0).astype(int) + (sf[["z_Pb","z_Mg","z_other"]].sum(axis=1)>0).astype(int) + (sf[["y_S","y_Se","y_Te"]].sum(axis=1)>0).astype(int)
lab = cls.map({0:"pure",1:"single",2:"dual",3:"triple"})
cnt = pd.crosstab(lab, t.host)
f, ax = plt.subplots(figsize=(6,4)); cnt.plot.bar(ax=ax); ax.set_ylabel("rows"); ax.set_title("Doping class coverage (target family)")
guard.fig(2, "doping_class_coverage", f,
    "Rows per doping class: " + ", ".join(f"{k}={int(v)}" for k, v in lab.value_counts().items()) +
    ". Triple-co-doped compositions are essentially absent, so every triple candidate the screen ranks is an extrapolation and must be flagged.",
    state_dir=HERE)
f, ax = plt.subplots(figsize=(6,4))
ax.hist([df.loc[tm & ~df.is_target_family,"T_K"], t.T_K], bins=30, stacked=True, label=["source (all other)","target SnS/SnSe"])
ax.axvspan(300,600,color="g",alpha=.1); ax.legend(); ax.set_xlabel("T [K]")
guard.fig(2, "temperature_coverage", f,
    f"{int(((t.T_K>=300)&(t.T_K<=600)).sum())} of {len(t)} target rows lie in the 300-600 K window (green). Training uses all temperatures; predictions are only reported in the window.",
    state_dir=HERE)
print(json.dumps(rep, indent=1, default=str)); print(cnt)
