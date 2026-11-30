"""CAD/CAM ceramics corpus: 4 materials x 3 thicknesses, specimen-level.

Source: data/Flexural strength ceramics data.xlsx, the deposited data file of
F1000Research 2024;13:1310, "Effect of thermocycling on flexural strength of
dental CAD/CAM ceramics of variable thicknesses and structures".

LAYOUT IS POSITIONAL AND UNDOCUMENTED. The sheet carries no material column.
Material identity lives in sparse annotation cells in column H placed at
irregular rows, next to a group mean in column I. The data are ordered as four
30-row material blocks (ALD, ZLS, LD, LE), each holding 10 specimens at 0.5,
then 1.0, then 1.5 mm. That reading is not assumed: `load()` recomputes all
twelve group means and asserts they reproduce the twelve means stated in
column I exactly, so a reordered or edited sheet fails loudly instead of
silently mislabelling materials.

NO THERMOCYCLING FACTOR IS PRESENT. The source study's factor is thermocycling,
but the sheet holds exactly 10 specimens per (material, thickness) cell and no
aging column. This file is therefore ONE ARM of that study and the sheet does
not say which. Until that is resolved with the authors, nothing here may be
described as aged or as unaged, and the data cannot be pooled with the aging
corpora.

Material codes, expanded from the source study's abbreviations:
  ALD  advanced lithium disilicate
  ZLS  zirconia-reinforced lithium silicate
  LD   lithium disilicate
  LE   leucite-reinforced glass-ceramic

No composition descriptors are available for these four. They are commercial
product classes, not formulations, so material identity here is a label and
cannot support the composition -> property generalisation the resin-composite
work relies on.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

DATA = (Path(__file__).resolve().parent.parent.parent
        / "data" / "Flexural strength ceramics data.xlsx")

MATERIAL_ORDER = ("ALD", "ZLS", "LD", "LE")
THICKNESS_ORDER = (0.5, 1.0, 1.5)
N_PER_CELL = 10

MATERIAL_NAMES = {
    "ALD": "advanced lithium disilicate",
    "ZLS": "zirconia-reinforced lithium silicate",
    "LD": "lithium disilicate",
    "LE": "leucite-reinforced glass-ceramic",
}

#: Group means printed in column I of the sheet, used as a checksum on the
#: positional layout rather than as data.
STATED_MEANS = {
    ("ALD", 0.5): 198.501, ("ALD", 1.0): 246.954, ("ALD", 1.5): 281.184,
    ("ZLS", 0.5): 223.380, ("ZLS", 1.0): 275.991, ("ZLS", 1.5): 309.083,
    ("LD", 0.5): 210.649, ("LD", 1.0): 267.393, ("LD", 1.5): 301.957,
    ("LE", 0.5): 191.233, ("LE", 1.0): 231.448, ("LE", 1.5): 268.105,
}

PROPERTIES = ("flexural_strength_MPa", "flexural_modulus_MPa", "flexural_strain")


def load(path: Path | None = None) -> pd.DataFrame:
    """Specimen-level long frame, 120 rows, with the layout verified."""
    import openpyxl

    src = path or DATA
    ws = openpyxl.load_workbook(src, data_only=True)["Sheet1"]
    rows = list(ws.iter_rows(min_row=2, values_only=True))
    if len(rows) != len(MATERIAL_ORDER) * len(THICKNESS_ORDER) * N_PER_CELL:
        raise ValueError(f"expected 120 data rows, found {len(rows)}")

    recs = []
    for mi, mat in enumerate(MATERIAL_ORDER):
        for ti, thick in enumerate(THICKNESS_ORDER):
            start = mi * 30 + ti * N_PER_CELL
            block = rows[start:start + N_PER_CELL]
            col_thickness = {r[0] for r in block}
            if col_thickness != {thick}:
                raise ValueError(
                    f"layout check failed: block for {mat} {thick} mm carries "
                    f"thickness {col_thickness}")
            for j, r in enumerate(block):
                recs.append({
                    "study": "f1000_2024_ceramics",
                    "material": mat,
                    "material_name": MATERIAL_NAMES[mat],
                    "thickness_mm": float(thick),
                    "specimen": j + 1,
                    "flexural_strength_MPa": float(r[1]),
                    "flexural_strain": float(r[2]),
                    "force_at_break_N": float(r[3]),
                    "flexural_modulus_MPa": float(r[4]),
                })
    df = pd.DataFrame(recs)

    # checksum: the twelve recomputed means must reproduce column I exactly
    got = (df.groupby(["material", "thickness_mm"])["flexural_strength_MPa"]
             .mean().round(3))
    for (mat, thick), expected in STATED_MEANS.items():
        actual = float(got.loc[(mat, thick)])
        if abs(actual - expected) > 0.01:
            raise ValueError(
                f"layout checksum failed for {mat} at {thick} mm: "
                f"recomputed {actual}, sheet states {expected}. The positional "
                f"material assignment is no longer valid for this file.")
    df.attrs["layout_verified"] = True
    df.attrs["thermocycling_arm"] = "unknown"
    return df


def cell_means(df: pd.DataFrame) -> pd.DataFrame:
    """One row per (material, thickness) cell."""
    g = df.groupby(["material", "thickness_mm"])
    out = g.agg(
        n=("specimen", "size"),
        strength_mean=("flexural_strength_MPa", "mean"),
        strength_sd=("flexural_strength_MPa", "std"),
        modulus_mean=("flexural_modulus_MPa", "mean"),
        modulus_sd=("flexural_modulus_MPa", "std"),
    ).reset_index()
    out["strength_cv"] = out["strength_sd"] / out["strength_mean"]
    out["modulus_cv"] = out["modulus_sd"] / out["modulus_mean"]
    return out
