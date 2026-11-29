# Scoping report: datasets and a methodology for material selection

Written in response to: find new biomaterial datasets across dental, biotech,
scaffolding, surgical implant and surgical guide domains including 3D printing
and CAD/CAM; and propose a methodology that helps clinicians select a material,
with a defensible account of what AI contributes.

**Headline.** The obvious methodology — multi-criteria decision analysis to rank
dental materials — is already a crowded field and should not be the
contribution. The gap is one rung below it: **every published ranking takes
property values as given, and those values are not comparable across
laboratories.** This project has spent the last fortnight measuring exactly how
badly, which makes a decision-robustness framework both novel and already
half-built.

---

## 1. New data already on disk

`data/Flexural strength ceramics data.xlsx` (added 27 Nov) traces to
[F1000Research 2024;13:1310](https://f1000research.com/articles/13-1310/v1)
([PMC12322662](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12322662/)),
"Effect of thermocycling on flexural strength of dental CAD/CAM ceramics of
variable thicknesses and structures".

| | |
|---|---|
| design | 4 materials × 3 thicknesses × 10 specimens = **120 specimen-level rows** |
| materials | ALD, ZLS, LD, LE (advanced lithium disilicate; zirconia-reinforced lithium silicate; lithium disilicate; leucite-reinforced) |
| thickness | 0.5 / 1.0 / 1.5 mm |
| measured | flexural stress, flexural strain, force at break, Young's modulus |
| means | ALD 198→247→281, ZLS 223→276→309, LD 211→267→302, LE 191→231→268 MPa |

Three reasons this matters more than "one more dataset":

- It is **specimen-level**, which almost nothing else in these domains is.
- It is a **different material class** — glass-ceramics, not resin composites —
  so it tests whether anything learned on composites generalises.
- Its factor is **geometry (thickness), not aging**. Flexural strength rises
  monotonically with thickness in all four materials, which is a specimen-size
  effect rather than a material property. That is the same class of problem as
  the indenter-load confound found earlier: *a number from the literature is
  conditional on how the specimen was made and tested.*

**To check:** the source paper's factor is thermocycling, but the sheet carries
no thermocycling column. Either the 10 per cell are 5 aged + 5 unaged, or this
is one arm only. This must be resolved before the data is used — it is the
difference between 120 rows of one condition and a confounded mixture.

---

## 2. What open data actually exists, by domain

Searched across Zenodo, Dryad, Mendeley Data, figshare and the published
literature. The honest summary: **specimen-level open data is rare outside
resin composites, and in two of the requested domains it essentially does not
exist.**

### Verified and directly usable

| dataset | content | licence |
|---|---|---|
| [Mendeley 10.17632/6sdvyjdjxc.1](https://data.mendeley.com/datasets/6sdvyjdjxc/1) — Xu, Rutgers, 2021 | Lithium disilicate glass-ceramic, **125 bars in 5 groups of 25**, 3-point flexure. Factors are **specimen preparation**: polishing, edge chamfering (ISO 6872:2015), adhesive tape on the tensile side | **CC BY 4.0** |
| [Mendeley 10.17632/rd7536g5xb.1](https://data.mendeley.com/datasets/rd7536g5xb/1) — Ossa, U. Antioquia, Mar 2026 | **3D-printing** dental composite, designed **ceramic filler wt% series**. Flexural strength and modulus, compressive strength, Shore D, water sorption and solubility, viscosity, radiopacity, degree of conversion, critical energy, UV penetration depth | **CC BY 4.0** |

The first is disproportionately valuable and not for the obvious reason. It
quantifies how much **surface preparation alone** moves flexural strength — and
surface preparation is one of the uncontrolled differences between the
laboratories already pooled here (Randolph tested *unpolished* specimens; the
others did not state their grit). It converts a hand-waved limitation into a
measured term.

The second is a designed filler series on a 3D-printing resin, which is both a
requested domain and a direct test of whether the filler–property relationship
found in milled/packable composites holds for printed ones.

Caveat on both: the Mendeley file listings did not render, so confirm file
contents and whether rows are specimen-level before committing to either.

### Curated databases — useful, but not property data

| resource | what it is | fit |
|---|---|---|
| [DEBBIE](https://projectdebbie.github.io/) | EU H2020; **>350,000 text-mined and annotated biomaterials abstracts** with an ontology built for ML | literature-scale *annotation*, not measured property values. Good for building a candidate corpus; will not give you numbers |
| [BIOMATDB](https://www.biomatdb.eu/about/) | EU-funded; aims at chemico-physical, degradation and cytotoxicity profiles | closest thing to the target. Coverage reportedly thin for hydrogels and nanocomposites — verify before depending on it |
| cBiT | biomaterial **transcriptomics** with host molecular response | relevant only if biological response becomes a selection criterion |

Context worth quoting to your professor: a 2023 *Trends in Biotechnology*
opinion piece states there were then **no available databases or structured
datasets of biocompatibility data**. DEBBIE and BIOMATDB are the response to
that gap, and both are young.

### Thin to empty

- **Bone/tissue-engineering scaffolds.** The ML literature is active but trains
  largely on **synthetic** data — 5,000 Gibson–Ashby-generated configurations,
  1,000 voxelised TPMS scaffolds, 10,010 synthetic PLGA samples. These are
  simulation outputs, not measurements, and must not be used as experimental
  validation. I found no openly hosted measured scaffold database with porosity
  and modulus.
- **Surgical implants (titanium surfaces, osseointegration).** Papers are
  openly licensed; their **data is not deposited**. Reuse means re-typing
  means±SD from tables.
- **Surgical guides.** Same, and worse. The accuracy literature is well
  developed — tooth-supported guides give neck deviation 0.59 ± 0.18 mm against
  1.04 ± 0.26 (bone) and 1.47 ± 0.29 (mucosa); systematic reviews put mean
  deviation < 2 mm and angular < 8° — but **no raw deposits surfaced at all**.

**Implication for scope.** Dental restoratives, CAD/CAM ceramics and 3D-printed
resins have enough open data to support quantitative work now. Scaffolds,
implants and surgical guides do not, and a project promising to cover them
would be promising data that has to be either requested from authors or
generated.

---

## 3. The methodology: what is taken, and what is not

### Taken — do not propose this

Multi-criteria decision analysis for dental material selection is extensively
published:

- AHP-TOPSIS for **dental restorative composites**
- a developed MCDM solver (TOPSIS, VIKOR, extended WASPAS) for **dental implant
  biomaterials**
- seven **dental polymers** scored on ten criteria and ranked by five methods
  (AHP-VIKOR, -TOPSIS, -MOORA, -ELECTRE, -PROMETHEE)
- fuzzy AHP + TOPSIS for **spinal disc implants**
- a Fermatean-fuzzy method for **prosthetic restoration** selection (2025–26)

A further MCDM variant applied to a new material list is an incremental paper.

### The gap, and why we are unusually well placed to take it

Every one of those studies takes each property as **a single number per
material** — from a datasheet or one publication — and ranks. None asks whether
the ranking survives the uncertainty in those inputs. The work already done in
this repository says it probably does not:

| finding | magnitude |
|---|---|
| between-laboratory offset on the same product | up to **+49.8 %** on Vickers hardness (Öz vs Łódź; and +50 % model residual on an independent study) |
| within-laboratory repeatability, for contrast | sd(log HV) = **0.022** |
| "filler content" has three incompatible definitions | manufacturer vs TGA `W_i` differ by up to **12 wt%**; switching definition **removed significance in 2 of 4** headline tests |
| protocol non-comparability | **8 of 14** protocol features are exercised by only one laboratory |
| per-laboratory additive offset is mis-specified | single-anchor estimates span **−0.740…+0.204** within one laboratory |
| an uncalibrated model on a new laboratory | **worse than a trivial baseline** (+0.260 log RMSE, CI [+0.063, +0.492]) |
| a calibrated model on a new laboratory | **indistinguishable from** that trivial baseline (−0.017, CI [−0.202, +0.200]) |

Measurement methods differ by a factor of ten in indenter load (1 N to 1000 gf)
and one "hardness" in the corpus is a converted Martens number from dried
specimens. An MCDM ranking built on such inputs is precise about arithmetic and
silent about whether the comparison is decidable at all.

### Proposed contribution: decidability, not ranking

> **Shift the question from "which material is best?" to "which pairwise
> comparisons between materials are actually decidable given the measurement
> uncertainty in the published evidence — and which are not?"**

The deliverable for a clinician is not a winner. It is a **decidability map**:
pairs separated robustly, pairs whose order flips under plausible
re-weighting or re-definition, and pairs that cannot be ordered from published
data at all. The last category is the clinically honest and currently missing
output.

Four stages, three of which are already built here:

1. **Evidence base with provenance.** Property records carrying laboratory,
   protocol sequence, measurement method, specimen preparation and the
   *definition* of each composition variable. Built: `protocal/pooled.py`,
   `protocal/protocols.py`, `protocal/methods.py`, `protocal/filler.py`.
2. **Harmonisation with honest limits.** Offset estimation from shared
   products, reported with its failure modes. Built, including the negative
   results: `scripts/anchor_sweep.py`, `scripts/external_validation.py`.
3. **Propagate three uncertainty sources into the decision** — between-laboratory
   offset, definitional ambiguity, protocol non-comparability — rather than
   collapsing each property to a point estimate. *This is the new work.*
4. **Report rank stability.** Probability that A outranks B; which criteria
   weightings flip it; which comparisons never resolve. *New work.*

A reasonable title: *"When is a material-selection recommendation decidable?
Rank stability under cross-laboratory measurement uncertainty in dental
materials."*

Honest risk: the result may be that very few comparisons are robustly
decidable. That is a publishable and useful finding, but it is a negative one,
and it should be committed to in advance rather than discovered and reframed.

---

## 4. What AI adds — and what it does not

**Does:**

- **Extraction at scale.** Turning published tables into structured property
  records with cell-level provenance. Partly built (`scripts/literature_search.py`,
  `scripts/extract_tables.py`); this is the only way to reach the hundreds of
  studies that will never deposit data, and it is where DEBBIE-style text mining
  is a genuine asset.
- **Imputation under sparsity.** Literature property matrices are mostly empty.
  Composition features predict an unseen composite better than knowing which
  laboratory measured it (ridge +0.179 log-RMSE over a per-laboratory mean,
  25/29 products, **p = 8×10⁻⁵**) — a real, replicated result.
- **Harmonisation.** Offset estimation across laboratories, with the measured
  caveat that it is necessary but not sufficient.
- **Uncertainty quantification and propagation** into the decision. The core
  contribution.

**Does not, and claiming otherwise would contradict our own data:**

- **AI does not select the material.** On an independent study the uncalibrated
  model was *worse* than ignoring the model, and the calibrated model merely
  *matched* a baseline using the same reference measurements and no model.
- **Model sophistication buys nothing here.** Ridge, random forest and the
  hierarchical model are statistically indistinguishable (p = 0.28–0.85). A
  linear model with interpretable coefficients is the right deliverable, and for
  a clinical audience that is a feature.

The defensible framing is **AI as the instrument that makes heterogeneous
evidence comparable and quantifies how far it can be trusted** — not as the
decision-maker. That is also the framing most likely to survive review by
clinicians.

---

## 5. Recommended next steps

1. **Resolve the thermocycling ambiguity** in the new ceramics file. Cheap,
   and everything downstream depends on it.
2. **Pull both Mendeley datasets** (CC BY 4.0, verified). The Xu
   polishing/chamfering/tape data converts "specimen preparation differs between
   laboratories" from a limitation into a measured term; the Ossa filler series
   extends the filler finding to 3D printing.
3. **Decide the scope honestly.** Restoratives + CAD/CAM ceramics + printed
   resins are supportable now. Scaffolds, implants and guides are not, on open
   data. Propose the first three and name the others as future work rather than
   promising coverage.
4. **Pre-register the decidability analysis** before building it. The
   external-validation episode showed how much the conclusion moves with
   analyst choices; a freeze is what made that result informative.
5. **Evaluate BIOMATDB's actual coverage** before relying on it, and treat
   DEBBIE as a corpus-building tool rather than a property source.

## 6. Repository state — needs your attention

The working tree has uncommitted changes I did not make, including deletions of
`output/PREREG_EXTERNAL_VALIDATION.md` (the frozen protocol),
`output/CAPSTONE_EXPERIMENT.md` and `protocal/alrahlah.py`, plus new untracked
work (`protocal/aging_response.py` introducing an `ikeda_2019` study,
`scripts/kan_transfer.py` fitting a Kolmogorov–Arnold network to the frozen
transfer split, `scripts/extract_protocol_expansion.py` for seven linked
datasets, and `tests/`).

All three deleted files are recoverable from commit `fe34e9b`. **The
pre-registration deletion matters most**: its value is that the git history
shows it preceded the validation data, so it should be restored rather than
rewritten. I have not touched any of this.
