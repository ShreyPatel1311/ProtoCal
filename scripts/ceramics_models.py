#!/usr/bin/env python
"""Models for flexural strength and modulus on the CAD/CAM ceramics corpus.

Four materials x three thicknesses x ten specimens, specimen-level.

Two structural limits are stated up front because they bound what any model
here can mean:

  * THERE IS NO VICKERS HARDNESS IN THIS DATASET. It holds flexural stress,
    flexural strain, force at break and an automatic Young's modulus. Hardness
    cannot be fitted from it, and the ceramics share no product with the
    five-laboratory hardness corpus, so the two cannot be joined.
  * THERE ARE NO COMPOSITION DESCRIPTORS. ALD / ZLS / LD / LE are commercial
    product classes, not formulations. Material identity is therefore a label,
    and a model over four one-hot materials and three thicknesses is a lookup
    table with twelve cells. Nothing here generalises to an unseen ceramic by
    composition, as the resin-composite work does by filler loading.

What the data CAN answer is the question it was designed around: how much of a
flexural property is set by specimen thickness rather than by material, and
whether a thickness trend learned on some materials transfers to another. Both
evaluation regimes below are built for that, and the anchored variant is the
clinically meaningful one -- you have measured a new ceramic at one thickness,
can you predict the others?
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import RidgeCV

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from protocal import ceramics                                 # noqa: E402

TARGETS = {"flexural_strength_MPa": "strength",
           "flexural_modulus_MPa": "modulus"}
ALPHAS = np.logspace(-3, 3, 25)


def rmse(a, b):
    return float(np.sqrt(np.mean((np.asarray(a) - np.asarray(b)) ** 2)))


def design(df: pd.DataFrame, mats: list[str]) -> np.ndarray:
    """Material one-hot ++ thickness (continuous, so a model may interpolate)."""
    oh = np.zeros((len(df), len(mats)))
    for i, m in enumerate(df["material"]):
        if m in mats:
            oh[i, mats.index(m)] = 1.0
    t = df["thickness_mm"].to_numpy(float).reshape(-1, 1)
    return np.hstack([oh, t, np.log(t)])


def monotonicity(df: pd.DataFrame) -> dict:
    """Is each property monotone in thickness, and in the same direction?

    A material's Young's modulus is a material constant and must not depend on
    how thick the test bar was. If the fitted modulus moves non-monotonically
    with thickness in every material, in the same pattern, that is an
    instrument or geometry artefact rather than a property.
    """
    out = {}
    for col in TARGETS:
        rows = {}
        for mat, g in df.groupby("material"):
            m = g.groupby("thickness_mm")[col].mean()
            v = m.to_numpy()
            rows[mat] = {
                "by_thickness": {str(k): round(float(x), 1)
                                 for k, x in m.items()},
                "monotone_increasing": bool(np.all(np.diff(v) > 0)),
                "monotone_decreasing": bool(np.all(np.diff(v) < 0)),
                "ratio_max_over_min": round(float(v.max() / v.min()), 2),
            }
        n_mono = sum(r["monotone_increasing"] or r["monotone_decreasing"]
                     for r in rows.values())
        out[col] = {"per_material": rows,
                    "n_monotone": n_mono,
                    "n_materials": len(rows)}
    return out


def variance_decomposition(df: pd.DataFrame) -> dict:
    """Share of variance taken by material, thickness and their interaction."""
    out = {}
    for col in TARGETS:
        y = np.log(df[col].to_numpy(float))
        grand = y.mean()
        mats = sorted(df["material"].unique())
        thks = sorted(df["thickness_mm"].unique())
        a_eff = {m: df.loc[df["material"] == m, col].pipe(np.log).mean() - grand
                 for m in mats}
        b_eff = {t: df.loc[df["thickness_mm"] == t, col].pipe(np.log).mean() - grand
                 for t in thks}
        ss_tot = float(((y - grand) ** 2).sum())
        ss_a = float(sum(len(df[df["material"] == m]) * a_eff[m] ** 2 for m in mats))
        ss_b = float(sum(len(df[df["thickness_mm"] == t]) * b_eff[t] ** 2 for t in thks))
        ss_ab = 0.0
        for m in mats:
            for t in thks:
                cell = df[(df["material"] == m) & (df["thickness_mm"] == t)]
                resid = np.log(cell[col]).mean() - grand - a_eff[m] - b_eff[t]
                ss_ab += len(cell) * resid ** 2
        ss_res = ss_tot - ss_a - ss_b - ss_ab
        out[col] = {k: round(100 * v / ss_tot, 1) for k, v in
                    [("material_pct", ss_a), ("thickness_pct", ss_b),
                     ("interaction_pct", ss_ab), ("residual_pct", ss_res)]}
        out[col]["interaction_over_residual"] = round(
            (ss_ab / 6) / (ss_res / (len(df) - 12)), 2)
    return out


def fit_all(Xtr, ytr, Xte):
    preds = {}
    preds["ridge"] = RidgeCV(alphas=ALPHAS).fit(Xtr, ytr).predict(Xte)
    preds["random_forest"] = RandomForestRegressor(
        n_estimators=500, min_samples_leaf=2, random_state=0,
        n_jobs=-1).fit(Xtr, ytr).predict(Xte)
    preds["grad_boost"] = GradientBoostingRegressor(
        n_estimators=300, learning_rate=0.05,
        random_state=0).fit(Xtr, ytr).predict(Xte)
    return preds


def regimes(df: pd.DataFrame, col: str) -> dict:
    mats = sorted(df["material"].unique())
    thks = sorted(df["thickness_mm"].unique())
    y = np.log(df[col].to_numpy(float))
    res: dict = {}

    # ---- leave-one-material-out, cold and anchored ----
    rows = []
    for held in mats:
        te = (df["material"] == held).to_numpy(); tr = ~te
        X = design(df, mats)
        base_grand = rmse(np.full(te.sum(), y[tr].mean()), y[te])
        # thickness-trend baseline: training mean at the same thickness
        tmean = {t: y[tr & (df["thickness_mm"] == t).to_numpy()].mean() for t in thks}
        base_thick = rmse([tmean[t] for t in df.loc[te, "thickness_mm"]], y[te])
        p = fit_all(X[tr], y[tr], X[te])
        cold = {k: rmse(v, y[te]) for k, v in p.items()}

        # anchored: the held-out material measured at ONE thickness only
        anch = {}
        for a_t in thks:
            is_a = te & (df["thickness_mm"] == a_t).to_numpy()
            rest = te & ~(df["thickness_mm"] == a_t).to_numpy()
            off = float(np.mean(y[is_a] - p["ridge"][np.isin(
                np.where(te)[0], np.where(is_a)[0])]))
            pred_rest = p["ridge"][np.isin(np.where(te)[0], np.where(rest)[0])] + off
            anch[str(a_t)] = {
                "rmse_anchored": round(rmse(pred_rest, y[rest]), 4),
                "rmse_cold_same_cells": round(rmse(
                    p["ridge"][np.isin(np.where(te)[0], np.where(rest)[0])],
                    y[rest]), 4),
                "offset": round(off, 4)}
        rows.append({"held_out_material": held, "n_test": int(te.sum()),
                     "rmse_train_grand_mean": round(base_grand, 4),
                     "rmse_thickness_mean": round(base_thick, 4),
                     **{f"rmse_{k}": round(v, 4) for k, v in cold.items()},
                     "anchored_by_thickness": anch})
    res["leave_one_material_out"] = rows

    # ---- leave-one-thickness-out ----
    rows = []
    for held in thks:
        te = (df["thickness_mm"] == held).to_numpy(); tr = ~te
        X = design(df, mats)
        base_grand = rmse(np.full(te.sum(), y[tr].mean()), y[te])
        mmean = {m: y[tr & (df["material"] == m).to_numpy()].mean() for m in mats}
        base_mat = rmse([mmean[m] for m in df.loc[te, "material"]], y[te])
        p = fit_all(X[tr], y[tr], X[te])
        rows.append({"held_out_thickness_mm": held, "n_test": int(te.sum()),
                     "extrapolation": bool(held in (min(thks), max(thks))),
                     "rmse_train_grand_mean": round(base_grand, 4),
                     "rmse_material_mean": round(base_mat, 4),
                     **{f"rmse_{k}": round(rmse(v, y[te]), 4) for k, v in p.items()}})
    res["leave_one_thickness_out"] = rows

    # ---- leave-one-cell-out ----
    rows = []
    for m in mats:
        for t in thks:
            te = ((df["material"] == m) & (df["thickness_mm"] == t)).to_numpy()
            tr = ~te
            X = design(df, mats)
            p = fit_all(X[tr], y[tr], X[te])
            mm = y[tr & (df["material"] == m).to_numpy()].mean()
            tm = y[tr & (df["thickness_mm"] == t).to_numpy()].mean()
            gm = y[tr].mean()
            rows.append({"material": m, "thickness_mm": t,
                         "rmse_additive_two_way": round(rmse(
                             np.full(te.sum(), mm + tm - gm), y[te]), 4),
                         **{f"rmse_{k}": round(rmse(v, y[te]), 4)
                            for k, v in p.items()}})
    res["leave_one_cell_out"] = rows
    return res


def main() -> int:
    df = ceramics.load()
    out = {"n_specimens": int(len(df)),
           "materials": sorted(df["material"].unique()),
           "thicknesses_mm": sorted(df["thickness_mm"].unique()),
           "vickers_hardness_present": False,
           "composition_descriptors_present": False,
           "thermocycling_arm": df.attrs["thermocycling_arm"]}

    print("=" * 92)
    print(f"CAD/CAM ceramics: {len(df)} specimens, "
          f"{df['material'].nunique()} materials x {df['thickness_mm'].nunique()} "
          f"thicknesses, layout verified against the sheet's own group means")
    print("NOTE: no Vickers hardness in this dataset; no composition descriptors")
    print("=" * 92)

    out["monotonicity"] = monotonicity(df)
    print("\n--- Is each property monotone in thickness? ---")
    for col, r in out["monotonicity"].items():
        print(f"  {col}: monotone in {r['n_monotone']}/{r['n_materials']} materials")
        for mat, d in r["per_material"].items():
            print(f"     {mat:4s} {d['by_thickness']}  "
                  f"max/min={d['ratio_max_over_min']}  "
                  f"{'monotone' if d['monotone_increasing'] or d['monotone_decreasing'] else 'NON-MONOTONE'}")

    out["variance_decomposition"] = variance_decomposition(df)
    print("\n--- Variance decomposition (log scale) ---")
    for col, r in out["variance_decomposition"].items():
        print(f"  {col}: material {r['material_pct']}%  thickness {r['thickness_pct']}%"
              f"  interaction {r['interaction_pct']}%  residual {r['residual_pct']}%"
              f"  (inter/resid {r['interaction_over_residual']})")

    out["regimes"] = {}
    for col in TARGETS:
        print(f"\n{'='*92}\nTARGET: {col}\n{'='*92}")
        r = regimes(df, col)
        out["regimes"][col] = r

        print("\n  leave-one-MATERIAL-out (predict an unseen ceramic), log-RMSE")
        print(f"    {'held out':10s}{'grand':>8s}{'thickmean':>11s}{'ridge':>8s}"
              f"{'RF':>8s}{'GB':>8s}")
        for x in r["leave_one_material_out"]:
            print(f"    {x['held_out_material']:10s}{x['rmse_train_grand_mean']:8.3f}"
                  f"{x['rmse_thickness_mean']:11.3f}{x['rmse_ridge']:8.3f}"
                  f"{x['rmse_random_forest']:8.3f}{x['rmse_grad_boost']:8.3f}")
        print("\n    anchored: new ceramic measured at ONE thickness, predict the others")
        for x in r["leave_one_material_out"]:
            for t, d in x["anchored_by_thickness"].items():
                print(f"      {x['held_out_material']:4s} anchor@{t:>4s}mm  "
                      f"cold {d['rmse_cold_same_cells']:.3f} -> anchored "
                      f"{d['rmse_anchored']:.3f}  (offset {d['offset']:+.3f})")

        print("\n  leave-one-THICKNESS-out (predict an untested thickness), log-RMSE")
        print(f"    {'held out':10s}{'extrap':>8s}{'grand':>8s}{'matmean':>9s}"
              f"{'ridge':>8s}{'RF':>8s}{'GB':>8s}")
        for x in r["leave_one_thickness_out"]:
            print(f"    {x['held_out_thickness_mm']:<10}{str(x['extrapolation']):>8s}"
                  f"{x['rmse_train_grand_mean']:8.3f}{x['rmse_material_mean']:9.3f}"
                  f"{x['rmse_ridge']:8.3f}{x['rmse_random_forest']:8.3f}"
                  f"{x['rmse_grad_boost']:8.3f}")

        cells = r["leave_one_cell_out"]
        print("\n  leave-one-CELL-out, mean over 12 cells")
        for k in ("additive_two_way", "ridge", "random_forest", "grad_boost"):
            v = np.mean([c[f"rmse_{k}"] for c in cells])
            print(f"    {k:18s} {v:.4f}")

    (ROOT / "output" / "ceramics_models.json").write_text(json.dumps(out, indent=2))
    print("\nwrote output/ceramics_models.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
