#!/usr/bin/env python3
"""
Reproducible biomechanical, statistical, and numerical-stability analysis of
3D HemoCell (LBM-IBM) red blood cell simulations across six haematological
conditions.

Outputs:
  - results/summary_tables.json
  - results/figures/fig1_stability_and_attrition.{pdf,png}
  - results/figures/fig2_matched_horizon_biomarkers.{pdf,png}
  - results/figures/fig3_radial_cfl_and_poiseuille.{pdf,png}
  - results/figures/fig4_pca_and_classification.{pdf,png}
  - results/figures/fig5_stable_trio_microcytic.{pdf,png}
"""

from __future__ import annotations

import json
import sys
from itertools import combinations
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "cross_slot_toolkit"))
import physics_engine as pe

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

OUT_DIR = ROOT / "results"
FIG_DIR = OUT_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

DT_SEC = 1e-7
DT_MS = DT_SEC * 1e3
MATCHED_HORIZON = 31900
EARLY_HORIZON = 5000

CONDITIONS = [
    "Healthy",
    "ThalassemiaAlpha",
    "ThalassemiaBeta",
    "Diabetes",
    "SickleCell",
    "Malaria",
]
STABLE_TRIO = ["Healthy", "ThalassemiaAlpha", "ThalassemiaBeta"]
RIGID_TRIO = ["Diabetes", "SickleCell", "Malaria"]

LABELS = {
    "Healthy": "Healthy",
    "ThalassemiaAlpha": "Thalassaemia α",
    "ThalassemiaBeta": "Thalassaemia β",
    "Diabetes": "Diabetes",
    "SickleCell": "Sickle Cell",
    "Malaria": "Malaria",
}
SHORT_LABELS = {
    "Healthy": "Healthy",
    "ThalassemiaAlpha": "Thal-α",
    "ThalassemiaBeta": "Thal-β",
    "Diabetes": "Diabetes",
    "SickleCell": "Sickle",
    "Malaria": "Malaria",
}
PALETTE = {
    "Healthy": "#1B4965",
    "ThalassemiaAlpha": "#3D85C6",
    "ThalassemiaBeta": "#62B6CB",
    "Diabetes": "#E09F3E",
    "SickleCell": "#B23A48",
    "Malaria": "#6D2E46",
}

matplotlib.rcParams.update({
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.8,
    "axes.labelsize": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.0,
    "figure.facecolor": "white",
    "axes.facecolor": "#FAFBFD",
    "axes.edgecolor": "#9AA5B1",
    "grid.color": "#DCE3EA",
    "grid.linewidth": 0.5,
    "grid.linestyle": "--",
    "savefig.facecolor": "white",
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.12,
})


def cliffs_delta(x: np.ndarray, y: np.ndarray) -> float:
    """Exact Cliff's delta effect size in [-1, 1]."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    diff = x[:, None] - y[None, :]
    return float((np.sum(diff > 0) - np.sum(diff < 0)) / (len(x) * len(y)))


def bootstrap_ci(arr: np.ndarray, n_boot: int = 2000, seed: int = 42) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    arr = np.asarray(arr, dtype=float)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    means = arr[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(lo), float(hi)


def compute_cell_features(df: pd.DataFrame, yc: float, zc: float, min_obs: int = 5) -> pd.DataFrame:
    """Compute per-cell trajectory features directly from 3D time-series data."""
    records = []
    for (cond, cid), g in df.groupby(["condition", "cellId"], sort=False):
        if len(g) < min_obs:
            continue
        g = g.sort_values("timestep")
        x = g["X"].to_numpy()
        y = g["Y"].to_numpy()
        z = g["Z"].to_numpy()
        t = g["timestep"].to_numpy()
        area = g["area"].to_numpy() * 1e12     # um^2
        vol = g["volume"].to_numpy() * 1e18    # um^3
        spd = g["speed"].to_numpy() * 1e3      # mm/s
        r = np.sqrt((y - yc) ** 2 + (z - zc) ** 2) * 1e6  # um

        dx = np.diff(x)
        dy = np.diff(y)
        dz = np.diff(z)
        # Exclude periodic wrap-around jumps (> 20 um in a single step)
        step_dist = np.sqrt(dx ** 2 + dy ** 2 + dz ** 2)
        valid_steps = step_dist < 20e-6
        path_len = float(step_dist[valid_steps].sum())
        net_disp = float(np.sqrt((x[-1] - x[0]) ** 2 + (y[-1] - y[0]) ** 2 + (z[-1] - z[0]) ** 2))
        tortuosity = min(path_len / (net_disp + 1e-30), 5.0) if net_disp > 1e-12 else 1.0

        dur_ms = (t[-1] - t[0]) * DT_MS
        y_range_um = float((y.max() - y.min()) * 1e6)
        r_range_um = float(r.max() - r.min())
        net_radial_drift = float(r[-1] - r[0])  # negative = inward migration toward axis

        mean_a = float(area.mean())
        mean_v = float(vol.mean())
        mean_spd = float(spd.mean())

        records.append({
            "condition": cond,
            "cellId": int(cid),
            "n_obs": int(len(g)),
            "t_start": int(t[0]),
            "t_end": int(t[-1]),
            "dur_ms": float(dur_ms),
            "mean_area_um2": mean_a,
            "std_area_um2": float(area.std(ddof=1)),
            "max_area_stretch_pct": float(100.0 * (area.max() - area[0]) / (area[0] + 1e-30)),
            "mean_vol_um3": mean_v,
            "std_vol_um3": float(vol.std(ddof=1)),
            "DI": float(area.std(ddof=1) / mean_a),
            "Vv": float(vol.std(ddof=1) / mean_v),
            "sa_to_vol": float(mean_a / mean_v),
            "mean_speed_mms": mean_spd,
            "speed_cv": float(spd.std(ddof=1) / (mean_spd + 1e-30)),
            "y_range_um": y_range_um,
            "y_rate_um_per_ms": float(y_range_um / (dur_ms + 1e-12)),
            "r_mean_um": float(r.mean()),
            "r_range_um": r_range_um,
            "r_rate_um_per_ms": float(r_range_um / (dur_ms + 1e-12)),
            "net_radial_drift_um": net_radial_drift,
            "tortuosity": float(tortuosity),
        })
    return pd.DataFrame(records)


def run_stat_tests(df: pd.DataFrame, metrics: list[str], groups: list[str]) -> dict:
    """Kruskal-Wallis omnibus + pairwise Mann-Whitney U with Holm-Bonferroni & Cliff's delta."""
    out = {}
    for m in metrics:
        arrays = [df.loc[df["condition"] == c, m].dropna().to_numpy() for c in groups]
        kw_h, kw_p = stats.kruskal(*arrays)
        # Epsilon-squared effect size for Kruskal-Wallis
        n_tot = sum(len(a) for a in arrays)
        eps_sq = float((kw_h - len(groups) + 1) / (n_tot - len(groups)))

        pairs = []
        raw_ps = []
        for c1, c2 in combinations(groups, 2):
            a1 = df.loc[df["condition"] == c1, m].dropna().to_numpy()
            a2 = df.loc[df["condition"] == c2, m].dropna().to_numpy()
            u_stat, p_val = stats.mannwhitneyu(a1, a2, alternative="two-sided")
            cd = cliffs_delta(a1, a2)
            pairs.append({
                "pair": f"{c1} vs {c2}",
                "u_stat": float(u_stat),
                "p_raw": float(p_val),
                "cliffs_delta": cd,
                "median_1": float(np.median(a1)),
                "median_2": float(np.median(a2)),
            })
            raw_ps.append(p_val)

        # Holm-Bonferroni correction
        order = np.argsort(raw_ps)
        k = len(raw_ps)
        adj_ps = np.empty(k)
        running_max = 0.0
        for rank, idx in enumerate(order):
            val = min(1.0, raw_ps[idx] * (k - rank))
            running_max = max(running_max, val)
            adj_ps[idx] = running_max
        for i, p_adj in enumerate(adj_ps):
            pairs[i]["p_holm"] = float(p_adj)

        per_cond = {}
        for c in groups:
            a = df.loc[df["condition"] == c, m].dropna().to_numpy()
            ci_lo, ci_hi = bootstrap_ci(a)
            per_cond[c] = {
                "n": int(len(a)),
                "mean": float(a.mean()),
                "std": float(a.std(ddof=1)),
                "median": float(np.median(a)),
                "iqr": float(np.percentile(a, 75) - np.percentile(a, 25)),
                "ci95": [ci_lo, ci_hi],
            }

        out[m] = {
            "kruskal_H": float(kw_h),
            "kruskal_p": float(kw_p),
            "epsilon_squared": eps_sq,
            "per_condition": per_cond,
            "pairwise": pairs,
        }
    return out


def save_fig(fig: plt.Figure, name: str) -> None:
    fig.savefig(FIG_DIR / f"{name}.pdf")
    fig.savefig(FIG_DIR / f"{name}.png", dpi=300)
    plt.close(fig)


def main() -> None:
    print("Loading datasets...")
    master = pd.read_csv(ROOT / "master_rbc_dataset.csv")
    orig_feat = pd.read_csv(ROOT / "rbc_cell_features.csv")

    # Estimate cylindrical tube axis from Healthy + Thalassemia steady-state extents
    yc = 0.5 * (master["Y"].min() + master["Y"].max())
    zc = 0.5 * (master["Z"].min() + master["Z"].max())
    master["r_um"] = np.sqrt((master["Y"] - yc) ** 2 + (master["Z"] - zc) ** 2) * 1e6
    r_max_obs = float(master["r_um"].max())
    # Tube wall radius R ~ 12.5 um (50 lattice nodes * 0.5 um = 25 um diameter)
    r_tube_um = 12.5
    master["r_norm"] = master["r_um"] / r_tube_um
    master["t_ms"] = master["timestep"] * DT_MS
    master["area_um2"] = master["area"] * 1e12
    master["vol_um3"] = master["volume"] * 1e18
    master["speed_mms"] = master["speed"] * 1e3

    print("Computing cell-level features across three horizons...")
    feat_full = compute_cell_features(master, yc, zc)
    feat_matched = compute_cell_features(master[master["timestep"] <= MATCHED_HORIZON], yc, zc)
    feat_early = compute_cell_features(master[(master["timestep"] >= 100) & (master["timestep"] <= EARLY_HORIZON)], yc, zc)
    feat_stable_full = feat_full[feat_full["condition"].isin(STABLE_TRIO)].copy()

    # Stability & attrition audit
    stability_audit = {}
    for cond in CONDITIONS:
        g = master[master["condition"] == cond]
        t_counts = g.groupby("timestep")["cellId"].nunique()
        a0 = float(g[g["timestep"] == 0]["area_um2"].mean())
        v0 = float(g[g["timestep"] == 0]["vol_um3"].mean())
        a_peak = float(g.groupby("timestep")["area_um2"].mean().max())
        v_drift_pct = float(100.0 * abs(g["vol_um3"].mean() - v0) / v0)
        stability_audit[cond] = {
            "n_obs": int(len(g)),
            "n_cells_t0": int(t_counts.iloc[0]),
            "n_cells_final": int(t_counts.iloc[-1]),
            "max_timestep": int(g["timestep"].max()),
            "max_time_ms": float(g["timestep"].max() * DT_MS),
            "area_t0_um2": a0,
            "area_peak_mean_um2": a_peak,
            "area_inflation_pct": float(100.0 * (a_peak - a0) / a0),
            "vol_t0_um3": v0,
            "vol_mean_um3": float(g["vol_um3"].mean()),
            "vol_drift_pct": v_drift_pct,
            "stable_100k": bool(g["timestep"].max() >= 100000),
        }

    # Statistical tests
    key_metrics = ["DI", "Vv", "sa_to_vol", "y_rate_um_per_ms", "r_mean_um", "speed_cv", "tortuosity"]
    stats_matched = run_stat_tests(feat_matched, key_metrics, CONDITIONS)
    stats_early = run_stat_tests(feat_early, ["DI", "Vv", "sa_to_vol", "y_rate_um_per_ms", "r_mean_um", "mean_speed_mms"], CONDITIONS)
    stats_stable = run_stat_tests(feat_stable_full, ["DI", "Vv", "sa_to_vol", "y_range_um", "y_rate_um_per_ms", "r_mean_um", "mean_speed_mms"], STABLE_TRIO)

    # Radial CFL and Poiseuille velocity profile (matched horizon, t in [1000, 31900])
    m_flow = master[(master["timestep"] >= 1000) & (master["timestep"] <= MATCHED_HORIZON)].copy()
    cfl_summary = {}
    for cond in CONDITIONS:
        g = m_flow[m_flow["condition"] == cond]
        r95 = float(np.percentile(g["r_um"], 95))
        r99 = float(np.percentile(g["r_um"], 99))
        cfl_summary[cond] = {
            "r_mean_um": float(g["r_um"].mean()),
            "r_std_um": float(g["r_um"].std()),
            "r_95_um": r95,
            "cfl_est_um": float(r_tube_um - r95),
            "mean_vx_mms": float(g["velocity_x"].mean() * 1e3),
        }

    # PCA & 5-fold Stratified Cross-Validation Classification
    ml_features = ["DI", "Vv", "sa_to_vol", "y_rate_um_per_ms", "speed_cv", "r_mean_um"]
    X_all = feat_matched[ml_features].to_numpy()
    y_all = feat_matched["condition"].to_numpy()

    pca_all = PCA(n_components=2, random_state=42)
    X_all_scaled = StandardScaler().fit_transform(X_all)
    pcs_all = pca_all.fit_transform(X_all_scaled)

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    clf_lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, random_state=42))
    clf_rf = RandomForestClassifier(n_estimators=300, random_state=42)

    pred_lr_all = cross_val_predict(clf_lr, X_all, y_all, cv=skf)
    pred_rf_all = cross_val_predict(clf_rf, X_all, y_all, cv=skf)

    # Also test Stable-Trio ONLY (100% artifact-free!)
    stable_ml_feats = ["sa_to_vol", "mean_vol_um3", "DI", "y_rate_um_per_ms", "r_mean_um", "mean_speed_mms"]
    X_st = feat_stable_full[stable_ml_feats].to_numpy()
    y_st = feat_stable_full["condition"].to_numpy()
    pred_lr_st = cross_val_predict(clf_lr, X_st, y_st, cv=skf)
    pred_rf_st = cross_val_predict(clf_rf, X_st, y_st, cv=skf)

    # And test Stable-Trio WITHOUT raw volume/SA:V (purely dynamic mechanical features!)
    dyn_feats = ["DI", "Vv", "y_rate_um_per_ms", "r_mean_um", "speed_cv", "mean_speed_mms"]
    X_st_dyn = feat_stable_full[dyn_feats].to_numpy()
    pred_rf_st_dyn = cross_val_predict(clf_rf, X_st_dyn, y_st, cv=skf)

    ml_summary = {
        "all6_matched_horizon": {
            "n_cells": int(len(feat_matched)),
            "features": ml_features,
            "pca_explained_var": [float(v) for v in pca_all.explained_variance_ratio_],
            "pca_loadings": {
                f: [float(pca_all.components_[0, i]), float(pca_all.components_[1, i])]
                for i, f in enumerate(ml_features)
            },
            "logreg_cv5_acc": float(accuracy_score(y_all, pred_lr_all)),
            "logreg_cv5_macro_f1": float(f1_score(y_all, pred_lr_all, average="macro")),
            "rf_cv5_acc": float(accuracy_score(y_all, pred_rf_all)),
            "rf_cv5_macro_f1": float(f1_score(y_all, pred_rf_all, average="macro")),
            "rf_confusion_matrix": confusion_matrix(y_all, pred_rf_all, labels=CONDITIONS).tolist(),
        },
        "stable_trio_full_100k": {
            "n_cells": int(len(feat_stable_full)),
            "features": stable_ml_feats,
            "logreg_cv5_acc": float(accuracy_score(y_st, pred_lr_st)),
            "logreg_cv5_macro_f1": float(f1_score(y_st, pred_lr_st, average="macro")),
            "rf_cv5_acc": float(accuracy_score(y_st, pred_rf_st)),
            "rf_cv5_macro_f1": float(f1_score(y_st, pred_rf_st, average="macro")),
            "rf_dynamic_only_cv5_acc": float(accuracy_score(y_st, pred_rf_st_dyn)),
            "rf_dynamic_only_cv5_macro_f1": float(f1_score(y_st, pred_rf_st_dyn, average="macro")),
            "rf_confusion_matrix": confusion_matrix(y_st, pred_rf_st, labels=STABLE_TRIO).tolist(),
        },
    }

    summary = {
        "dataset": {
            "master_rows": int(len(master)),
            "orig_feat_rows": int(len(orig_feat)),
            "matched_horizon_steps": MATCHED_HORIZON,
            "matched_horizon_ms": MATCHED_HORIZON * DT_MS,
            "early_horizon_steps": EARLY_HORIZON,
            "tube_center_um": [float(yc * 1e6), float(zc * 1e6)],
            "max_observed_r_um": r_max_obs,
            "nominal_tube_radius_um": r_tube_um,
        },
        "stability_audit": stability_audit,
        "cfl_summary_matched": cfl_summary,
        "stats_matched_horizon": stats_matched,
        "stats_early_window": stats_early,
        "stats_stable_trio_100k": stats_stable,
        "ml_summary": ml_summary,
    }
    with open(OUT_DIR / "summary_tables.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Saved {OUT_DIR / 'summary_tables.json'}")

    # =========================================================================
    # FIGURE 0: Cross-Slot Extensional Flow & Diagnostic Mapping (from physics_engine.py)
    # =========================================================================
    print("Generating Fig 0: Cross-Slot Extensional Flow & Diagnostic Map...")
    dev = pe.DeviceParams(channel_width_um=290.0, channel_depth_um=265.0, flow_rate_mL_hr=1.0)
    fl = pe.FluidParams(viscosity_mPas=1.2, density_kgm3=1025.0, name="Blood Plasma")
    omega_rbc = 35.0  # s^-1, realistic plasma extensional strain rate
    flow = pe.FlowField(dev, fl)
    flow.Omega = omega_rbc
    mech = pe.MechanicsEngine(fl, omega_rbc)

    # Map the 6 HemoCell conditions onto SLS membrane parameters anchored to Healthy Gs = 2.5 uN/m
    sls_conditions = {
        "Healthy":          pe.ParticleParams("Healthy",          7.82, PALETTE["Healthy"],          "o", use_membrane=True, G0_mem_uNm=2.5,  G1_mem_uNm=4.0,  tau_mem_ms=0.10),
        "ThalassemiaAlpha": pe.ParticleParams("Thalassaemia α",   6.90, PALETTE["ThalassemiaAlpha"], "o", use_membrane=True, G0_mem_uNm=4.4,  G1_mem_uNm=5.5,  tau_mem_ms=0.10),
        "ThalassemiaBeta":  pe.ParticleParams("Thalassaemia β",   6.70, PALETTE["ThalassemiaBeta"],  "o", use_membrane=True, G0_mem_uNm=5.0,  G1_mem_uNm=6.0,  tau_mem_ms=0.10),
        "Diabetes":         pe.ParticleParams("Diabetes",         7.82, PALETTE["Diabetes"],         "s", use_membrane=True, G0_mem_uNm=4.0,  G1_mem_uNm=5.5,  tau_mem_ms=0.22),
        "SickleCell":       pe.ParticleParams("Sickle Cell",      7.60, PALETTE["SickleCell"],       "^", use_membrane=True, G0_mem_uNm=10.0, G1_mem_uNm=13.0, tau_mem_ms=0.35),
        "Malaria":          pe.ParticleParams("Malaria",          7.40, PALETTE["Malaria"],          "D", use_membrane=True, G0_mem_uNm=15.0, G1_mem_uNm=20.0, tau_mem_ms=0.55),
    }

    fig, axes = plt.subplots(1, 3, figsize=(13.6, 4.1))

    # Panel A: Cross-slot velocity field + hyperbolic trajectories
    Xg, Yg, Ug, Vg = flow.velocity_grid(L_um=380, n=45)
    spd_g = np.hypot(Ug, Vg) * 1e3
    axes[0].contourf(Xg * 1e6, Yg * 1e6, spd_g, levels=16, cmap="Blues", alpha=0.55)
    axes[0].streamplot(Xg * 1e6, Yg * 1e6, np.nan_to_num(Ug), np.nan_to_num(Vg),
                       color="#334E68", density=1.1, linewidth=0.75, arrowsize=0.8)
    for y0_u in [4.0, 15.0, 35.0]:
        tr = pe.compute_trajectory(-280.0, y0_u, omega_rbc, dev, n_pts=400)
        axes[0].plot(tr["x"] * 1e6, tr["y"] * 1e6, color="#B23A48", lw=1.4, alpha=0.85)
    axes[0].scatter([0], [0], color="#B23A48", s=40, zorder=6, label="Stagnation point")
    axes[0].set_xlim(-350, 350)
    axes[0].set_ylim(-350, 350)
    axes[0].set_aspect("equal")
    axes[0].set_xlabel("x (µm)")
    axes[0].set_ylabel("y (µm)")
    axes[0].set_title("A. Cross-Slot Extensional Field (W = 290 µm)")
    axes[0].legend(fontsize=7.5, loc="lower right", frameon=True, facecolor="white")

    # Panel B: Predicted SLS viscoelastic creep response in plasma (mu=1.2 mPa.s, Omega=35 s^-1)
    t_ms = np.linspace(0.0, 1.5, 400)
    t_s = t_ms * 1e-3
    cross_slot_summary = {}
    for cond in CONDITIONS:
        p = sls_conditions[cond]
        eps = mech.sls_strain(t_s, p.G0_mem, p.G1_mem, p.tau_mem, p.R)
        eps_ss = mech.equilibrium_strain(p)
        t90_ms = mech.time_to_pct(p, 0.9) * 1e3
        cross_slot_summary[cond] = {
            "diameter_um": p.diameter_um,
            "G_eff_Pa": float((p.G0_mem + p.G1_mem) / p.R),
            "tau_mem_ms": p.tau_mem_ms,
            "eps_ss_pct": float(100.0 * eps_ss),
            "t90_ms": float(t90_ms),
        }
        ls = "-" if cond in STABLE_TRIO else "--"
        axes[1].plot(t_ms, 100.0 * eps, color=PALETTE[cond], lw=1.8, ls=ls, label=LABELS[cond])
    axes[1].set_xlabel("Stagnation-Zone Dwell Time (ms)")
    axes[1].set_ylabel("Equatorial Strain ε(t) (%)")
    axes[1].set_title("B. Predicted Cross-Slot Creep (μ=1.2 mPa·s, Ω=35 s⁻¹)")
    axes[1].grid(True, alpha=0.5)
    axes[1].legend(fontsize=7.3, frameon=True, facecolor="white", loc="right")

    # Panel C: 2-Axis Diagnostic Plane (Rest SA:V vs. Cross-Slot Equilibrium Strain)
    for cond in CONDITIONS:
        sav_med = stats_matched["sa_to_vol"]["per_condition"][cond]["median"]
        eps_ss_pct = cross_slot_summary[cond]["eps_ss_pct"]
        axes[2].scatter([eps_ss_pct], [sav_med], color=PALETTE[cond], s=85, zorder=5, edgecolor="white", lw=0.9)
        dx_off = 0.08 if cond != "Healthy" else -0.45
        dy_off = 0.012 if cond not in ("SickleCell", "Diabetes") else -0.028
        axes[2].text(eps_ss_pct + dx_off, sav_med + dy_off, SHORT_LABELS[cond],
                     fontsize=8.0, fontweight="bold", color=PALETTE[cond])
    axes[2].set_xlabel("Cross-Slot Equilibrium Strain ε_ss (%)")
    axes[2].set_ylabel("Resting Surface-Area-to-Volume Ratio (µm⁻¹)")
    axes[2].set_title("C. Unified 2-Axis Diagnostic Landscape")
    axes[2].grid(True, alpha=0.5)

    fig.tight_layout()
    save_fig(fig, "fig0_cross_slot_device")

    summary["cross_slot_device_predictions"] = cross_slot_summary
    with open(OUT_DIR / "summary_tables.json", "w") as f:
        json.dump(summary, f, indent=2)

    # =========================================================================
    # FIGURE 1: Numerical Stability & Cell Attrition Audit
    # =========================================================================
    print("Generating Fig 1: Stability & Attrition Audit...")
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 3.9))
    for cond in CONDITIONS:
        g = master[master["condition"] == cond]
        ts = g.groupby("t_ms").agg(
            a_mean=("area_um2", "mean"),
            v_mean=("vol_um3", "mean"),
            n_cells=("cellId", "nunique"),
        ).reset_index()
        a0 = ts["a_mean"].iloc[0]
        v0 = ts["v_mean"].iloc[0]
        lw = 1.9 if cond in RIGID_TRIO else 1.5
        ls = "-" if cond in STABLE_TRIO else "--"
        axes[0].plot(ts["t_ms"], 100.0 * (ts["a_mean"] - a0) / a0, color=PALETTE[cond], lw=lw, ls=ls, label=LABELS[cond])
        axes[1].plot(ts["t_ms"], 100.0 * (ts["v_mean"] - v0) / v0, color=PALETTE[cond], lw=lw, ls=ls)
        axes[2].plot(ts["t_ms"], ts["n_cells"], color=PALETTE[cond], lw=lw, ls=ls)

    for ax in axes:
        ax.axvline(MATCHED_HORIZON * DT_MS, color="#52606D", lw=1.0, ls=":", alpha=0.85)
        ax.axvline(EARLY_HORIZON * DT_MS, color="#9AA5B1", lw=0.9, ls="-.", alpha=0.85)
        ax.grid(True, alpha=0.5)
        ax.set_xlabel("Simulation Time (ms)")

    axes[0].axhline(4.0, color="#B23A48", lw=0.8, ls=":", alpha=0.6)
    axes[0].text(5.2, 6.0, "Physiological lysis (~4%)", fontsize=7.5, color="#B23A48")
    axes[0].set_ylabel("Mean Area Inflation (%)")
    axes[0].set_title("A. Membrane Area Drift")

    axes[1].set_ylabel("Mean Volume Drift (%)")
    axes[1].set_title("B. Volume Conservation")

    axes[2].set_ylabel("Active Cells in Domain")
    axes[2].set_title("C. Cell Attrition & Horizon Cutoff")
    axes[2].text(MATCHED_HORIZON * DT_MS + 0.15, 38, "Matched\n(3.19 ms)", fontsize=7.5, color="#52606D")

    handles, leg_labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, leg_labels, loc="upper center", bbox_to_anchor=(0.5, 1.07), ncol=6, frameon=False)
    fig.tight_layout()
    save_fig(fig, "fig1_stability_and_attrition")

    # =========================================================================
    # FIGURE 2: Matched-Horizon Biomechanical Biomarkers (t <= 31,900)
    # =========================================================================
    print("Generating Fig 2: Matched-Horizon Biomarkers...")
    panels = [
        ("y_rate_um_per_ms", "Lateral Migration Rate (µm/ms)", "A. Rate-Normalized Lateral Migration"),
        ("sa_to_vol", "SA : Volume Ratio (µm⁻¹)", "B. Surface-Area-to-Volume Ratio"),
        ("DI", "Area Fluctuation Index (σ_A / Ā)", "C. Membrane Area Fluctuation (DI)"),
        ("Vv", "Volume Variability (σ_V / V̄)", "D. Volume Variability (Vv)"),
        ("r_mean_um", "Mean Radial Position r̄ (µm)", "E. Mean Radial Position"),
        ("speed_cv", "Speed Coeff. of Variation (σ_v / v̄)", "F. Speed Variability"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(13.2, 7.2))
    axes = axes.flatten()
    x_pos = np.arange(len(CONDITIONS))
    for ax, (col, ylabel, title) in zip(axes, panels):
        data_list = [feat_matched.loc[feat_matched["condition"] == c, col].to_numpy() for c in CONDITIONS]
        parts = ax.violinplot(data_list, positions=x_pos, widths=0.68, showmeans=False, showmedians=False, showextrema=False)
        for body, c in zip(parts["bodies"], CONDITIONS):
            body.set_facecolor(PALETTE[c])
            body.set_edgecolor("none")
            body.set_alpha(0.32)
        for i, (vals, c) in enumerate(zip(data_list, CONDITIONS)):
            med = np.median(vals)
            q25, q75 = np.percentile(vals, [25, 75])
            ax.plot([i, i], [q25, q75], color=PALETTE[c], lw=2.2)
            ax.scatter([i], [med], color="white", edgecolor=PALETTE[c], s=28, zorder=4, lw=1.4)
        ax.set_xticks(x_pos)
        ax.set_xticklabels([SHORT_LABELS[c] for c in CONDITIONS], rotation=20, ha="right")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.grid(True, axis="y", alpha=0.5)
        kw_p = stats_matched[col]["kruskal_p"]
        eps2 = stats_matched[col]["epsilon_squared"]
        p_txt = "p < 1e-10" if kw_p < 1e-10 else f"p = {kw_p:.2e}"
        ax.text(0.98, 0.94, f"KW {p_txt}\nε² = {eps2:.2f}", transform=ax.transAxes,
                ha="right", va="top", fontsize=7.5, color="#334E68",
                bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#D9E2EC", alpha=0.9))
    fig.tight_layout()
    save_fig(fig, "fig2_matched_horizon_biomarkers")

    # =========================================================================
    # FIGURE 3: Radial Distribution (CFL) & Poiseuille Velocity Profile
    # =========================================================================
    print("Generating Fig 3: Radial CFL & Poiseuille Profile...")
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.4))

    # Panel A: Radial density P(r/R) for Stable Trio (100k) vs Rigid Trio (matched)
    r_bins = np.linspace(0.0, 0.95, 28)
    r_centers = 0.5 * (r_bins[:-1] + r_bins[1:])
    for cond in CONDITIONS:
        g = m_flow[m_flow["condition"] == cond]
        hist, _ = np.histogram(g["r_norm"], bins=r_bins, density=True)
        ls = "-" if cond in STABLE_TRIO else "--"
        axes[0].plot(r_centers, hist, color=PALETTE[cond], lw=1.8, ls=ls, label=LABELS[cond])
    axes[0].axvline(1.0, color="#102A43", lw=1.0, ls=":")
    axes[0].set_xlabel("Normalized Radial Position (r / R)")
    axes[0].set_ylabel("Probability Density")
    axes[0].set_title("A. Radial Cell Distribution (Matched Horizon)")
    axes[0].grid(True, alpha=0.5)
    axes[0].legend(frameon=True, facecolor="white", edgecolor="#D9E2EC")

    # Panel B: Velocity profile v_x(r/R) vs ideal Poiseuille parabola
    v_bins = np.linspace(0.0, 0.85, 14)
    v_centers = 0.5 * (v_bins[:-1] + v_bins[1:])
    for cond in STABLE_TRIO + ["Malaria"]:
        g = m_flow[m_flow["condition"] == cond].copy()
        g["r_bin"] = pd.cut(g["r_norm"], bins=v_bins)
        prof = g.groupby("r_bin", observed=False)["velocity_x"].agg(["mean", "count"]).reset_index()
        valid = prof["count"] >= 25
        axes[1].plot(v_centers[valid], prof.loc[valid, "mean"] * 1e3, "o-", ms=4, lw=1.7,
                     color=PALETTE[cond], label=LABELS[cond])
    # Reference Poiseuille parabola fitted to Healthy centerline speed
    h_g = m_flow[m_flow["condition"] == "Healthy"]
    v_center = float(h_g[h_g["r_norm"] < 0.25]["velocity_x"].mean() * 1e3)
    r_ref = np.linspace(0, 0.95, 100)
    axes[1].plot(r_ref, v_center * (1.0 - r_ref ** 2), color="#102A43", lw=1.3, ls=":", label="Ideal Poiseuille (1 - (r/R)²)")
    axes[1].set_xlabel("Normalized Radial Position (r / R)")
    axes[1].set_ylabel("Streamwise Velocity v_x (mm/s)")
    axes[1].set_title("B. Microvessel Velocity Profile & Plug Blunting")
    axes[1].grid(True, alpha=0.5)
    axes[1].legend(frameon=True, facecolor="white", edgecolor="#D9E2EC")

    fig.tight_layout()
    save_fig(fig, "fig3_radial_cfl_and_poiseuille")

    # =========================================================================
    # FIGURE 4: PCA Phenotypic Landscape & 5-Fold CV Confusion Matrices
    # =========================================================================
    print("Generating Fig 4: PCA & Classification...")
    fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.3))

    # Panel A: PCA scatter + loading vectors
    for cond in CONDITIONS:
        mask = y_all == cond
        axes[0].scatter(pcs_all[mask, 0], pcs_all[mask, 1], s=18, alpha=0.65,
                        color=PALETTE[cond], label=SHORT_LABELS[cond], edgecolors="none")
    scale = 2.8
    feat_nice = {"DI": "DI", "Vv": "Vv", "sa_to_vol": "SA:V", "y_rate_um_per_ms": "Lat. Rate", "speed_cv": "Speed CV", "r_mean_um": "r̄"}
    for i, f in enumerate(ml_features):
        vx, vy = pca_all.components_[0, i] * scale, pca_all.components_[1, i] * scale
        axes[0].arrow(0, 0, vx, vy, color="#102A43", width=0.02, head_width=0.12, alpha=0.75, length_includes_head=True)
        axes[0].text(vx * 1.15, vy * 1.15, feat_nice[f], fontsize=7.5, color="#102A43", fontweight="bold", ha="center")
    axes[0].set_xlabel(f"PC1 ({100*pca_all.explained_variance_ratio_[0]:.1f}% var)")
    axes[0].set_ylabel(f"PC2 ({100*pca_all.explained_variance_ratio_[1]:.1f}% var)")
    axes[0].set_title("A. Matched-Horizon PCA Biplot")
    axes[0].grid(True, alpha=0.5)
    axes[0].legend(ncol=2, fontsize=7.3, frameon=True, facecolor="white", edgecolor="#D9E2EC")

    # Panel B: 6-Class Random Forest Confusion Matrix (row-normalized %)
    cm_all = confusion_matrix(y_all, pred_rf_all, labels=CONDITIONS)
    cm_all_pct = 100.0 * cm_all / cm_all.sum(axis=1, keepdims=True)
    im1 = axes[1].imshow(cm_all_pct, cmap="Blues", vmin=0, vmax=100)
    axes[1].set_xticks(range(len(CONDITIONS)))
    axes[1].set_yticks(range(len(CONDITIONS)))
    axes[1].set_xticklabels([SHORT_LABELS[c] for c in CONDITIONS], rotation=35, ha="right", fontsize=7.8)
    axes[1].set_yticklabels([SHORT_LABELS[c] for c in CONDITIONS], fontsize=7.8)
    for i in range(len(CONDITIONS)):
        for j in range(len(CONDITIONS)):
            val = cm_all_pct[i, j]
            axes[1].text(j, i, f"{val:.0f}%", ha="center", va="center", fontsize=7.2,
                         color="white" if val > 55 else "#102A43")
    axes[1].set_xlabel("Predicted")
    axes[1].set_ylabel("True Condition")
    axes[1].set_title(f"B. All-6 RF 5-Fold CV (Acc {100*ml_summary['all6_matched_horizon']['rf_cv5_acc']:.1f}%)")

    # Panel C: Artifact-Free Stable-Trio Confusion Matrix
    cm_st = confusion_matrix(y_st, pred_rf_st, labels=STABLE_TRIO)
    cm_st_pct = 100.0 * cm_st / cm_st.sum(axis=1, keepdims=True)
    axes[2].imshow(cm_st_pct, cmap="Blues", vmin=0, vmax=100)
    axes[2].set_xticks(range(len(STABLE_TRIO)))
    axes[2].set_yticks(range(len(STABLE_TRIO)))
    axes[2].set_xticklabels([SHORT_LABELS[c] for c in STABLE_TRIO], rotation=20, ha="right", fontsize=8.2)
    axes[2].set_yticklabels([SHORT_LABELS[c] for c in STABLE_TRIO], fontsize=8.2)
    for i in range(len(STABLE_TRIO)):
        for j in range(len(STABLE_TRIO)):
            val = cm_st_pct[i, j]
            axes[2].text(j, i, f"{val:.1f}%", ha="center", va="center", fontsize=8.5,
                         color="white" if val > 55 else "#102A43")
    axes[2].set_xlabel("Predicted")
    axes[2].set_ylabel("True Condition")
    axes[2].set_title(f"C. Stable-Trio 100k CV (Acc {100*ml_summary['stable_trio_full_100k']['rf_cv5_acc']:.1f}%)")

    fig.tight_layout()
    save_fig(fig, "fig4_pca_and_classification")

    # =========================================================================
    # FIGURE 5: Artifact-Free Deep Dive (Healthy vs Thal-alpha vs Thal-beta, 100k)
    # =========================================================================
    print("Generating Fig 5: Stable-Trio Deep Dive...")
    fig, axes = plt.subplots(1, 3, figsize=(12.8, 3.9))
    st_panels = [
        ("DI", "Deformability Index (σ_A / Ā)", "A. Equilibrium Membrane Fluctuation"),
        ("sa_to_vol", "SA : Volume Ratio (µm⁻¹)", "B. Microcytic Geometry (SA:V)"),
        ("r_mean_um", "Mean Radial Position r̄ (µm)", "C. Hydrodynamic Axial Focusing"),
    ]
    for ax, (col, ylabel, title) in zip(axes, st_panels):
        vals_list = [feat_stable_full.loc[feat_stable_full["condition"] == c, col].to_numpy() for c in STABLE_TRIO]
        bp = ax.boxplot(vals_list, patch_artist=True, widths=0.5, showfliers=False,
                        medianprops=dict(color="white", lw=1.8))
        for patch, c in zip(bp["boxes"], STABLE_TRIO):
            patch.set_facecolor(PALETTE[c])
            patch.set_alpha(0.82)
        ax.set_xticklabels([LABELS[c] for c in STABLE_TRIO], rotation=12, ha="right")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.grid(True, axis="y", alpha=0.5)
        p_val = stats_stable[col]["kruskal_p"]
        p_txt = "p < 1e-10" if p_val < 1e-10 else f"p = {p_val:.2e}"
        ax.text(0.97, 0.94, f"KW {p_txt}", transform=ax.transAxes, ha="right", va="top",
                fontsize=7.8, color="#334E68",
                bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#D9E2EC", alpha=0.9))

    fig.tight_layout()
    save_fig(fig, "fig5_stable_trio_microcytic")

    print("\n=== KEY RESULTS SUMMARY ===")
    print(f"All-6 Matched Horizon (n={len(feat_matched)}): PCA PC1+PC2 = {100*sum(pca_all.explained_variance_ratio_):.1f}%")
    print(f"  LogReg 5-fold CV Acc = {100*ml_summary['all6_matched_horizon']['logreg_cv5_acc']:.1f}% (macro F1 = {ml_summary['all6_matched_horizon']['logreg_cv5_macro_f1']:.3f})")
    print(f"  RF     5-fold CV Acc = {100*ml_summary['all6_matched_horizon']['rf_cv5_acc']:.1f}% (macro F1 = {ml_summary['all6_matched_horizon']['rf_cv5_macro_f1']:.3f})")
    print(f"Stable-Trio 100k (n={len(feat_stable_full)}):")
    print(f"  RF (all feats)     5-fold CV Acc = {100*ml_summary['stable_trio_full_100k']['rf_cv5_acc']:.1f}% (macro F1 = {ml_summary['stable_trio_full_100k']['rf_cv5_macro_f1']:.3f})")
    print(f"  RF (dynamic-only)  5-fold CV Acc = {100*ml_summary['stable_trio_full_100k']['rf_dynamic_only_cv5_acc']:.1f}% (macro F1 = {ml_summary['stable_trio_full_100k']['rf_dynamic_only_cv5_macro_f1']:.3f})")
    print("Done.")


if __name__ == "__main__":
    main()
