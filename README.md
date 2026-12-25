# Predicting At-Risk Primary Students in Sylhet, Bangladesh — Code

Code for the paper:

> **Predicting At-Risk Primary Students in Sylhet, Bangladesh: Grading Artifacts, Half-Yearly Signals, and the Class 3 Failure Breakpoint**
> Fazle Rabbi Rakib, Mahfuzur Rahman Emon, Md. Mehedi Hasan
> *SUST Journal of Science and Technology*, Vol. 35, No. 2 (2025; published 8 Nov 2026)
> DOI: [10.63512/sustjst.2025.2005](https://doi.org/10.63512/sustjst.2025.2005) ·
> [Article page](https://journals.sust.edu/index.php/sustjst/article/view/166) ·
> [PDF](https://journals.sust.edu/index.php/sustjst/article/view/166/83) · CC BY 4.0

**Dataset (de-identified):** https://doi.org/10.5281/zenodo.21761209
**Funding:** Promotional Research Grant 2025-26, Shahjalal University of Science and Technology

**Keywords:** at-risk prediction, conjunctive grading, early warning systems, machine learning,
primary education, curriculum transition

---

## The paper in brief

The study covers 4,632 students in Classes 1–5 at nine Sylhet schools of different types
(government, institutional, private, Islamic, girls-only, university-affiliated). Main results:

- **Early warning from half-yearly exams:** XGBoost trained on one year reaches 74.9% at-risk
  recall on the next year. Within a year, Random Forest reaches 88.8% accuracy (AUC 0.928) and
  cuts false-alarm interventions by 65% compared with the current half-yearly flagging.
- **Grading artefact:** 38.3% of GPA = 0 records are single-subject failures under the
  conjunctive grading rule. Mathematics is the failed subject in 55.5% of them.
- **Class 3 breakpoint:** Class 3 Mathematics failure rises from 8.5% to 28.8% across school
  types, which points to the national curriculum transition rather than individual schools.

## Citation

```bibtex
@article{rakib2026atrisk,
  title   = {Predicting At-Risk Primary Students in Sylhet, Bangladesh: Grading Artifacts, Half-Yearly Signals, and the Class 3 Failure Breakpoint},
  author  = {Rakib, Fazle Rabbi and Emon, Mahfuzur Rahman and Hasan, Md. Mehedi},
  journal = {SUST Journal of Science and Technology},
  volume  = {35},
  number  = {2},
  year    = {2026},
  doi     = {10.63512/sustjst.2025.2005},
  url     = {https://journals.sust.edu/index.php/sustjst/article/view/166}
}
```

---

## About this sample

These three scripts were developed through iterative human-AI collaboration across
47 working sessions.  Each script captures a different stage of the research pipeline
and a different kind of collaborative challenge — domain-driven data engineering,
ML/XAI design under evolving research questions, and ethics-aware anonymisation that
required careful edge-case reasoning.

The scripts are production-grade in the sense that they ran against real school data
and produced the numbers reported in the paper.  They were not written in
one pass: each reflects decisions, corrections, and refinements that emerged from
dialogue between the researcher's domain knowledge and AI-assisted implementation.

---

## Scripts

### `consolidate_and_clean.py` — Data engineering
Merges half-yearly and annual exam records from 9 schools (Excel + CSV sources) into
a single analysis-ready dataset of 4,632 students × 363 columns.

What required iteration here:
- STEM teacher detection: a regex + keyword heuristic that was revised three times as
  cross-validation against sohopathi.com revealed school-specific labelling artefacts
  (SGPHS STEM=0 was a data artefact; SJIS whole-school STEM count included college staff)
- Multi-school merge keys: OHS lacked a `year` column; SGPHS had Day/Morning shifts
  encoded inconsistently across files; each required a bespoke normalisation rule
- Feature engineering: `Academic_Velocity`, `Merit_Shift`, `Subject_Disparity` were
  defined in collaboration — the researcher specified the research construct, the AI
  proposed the operationalisation, and both were revised against EDA outputs

### `run_module_a.py` — Machine learning + XAI
Trains and evaluates Logistic Regression, Random Forest, and XGBoost for at-risk
prediction.  Implements three validation strategies: 5-fold stratified CV, temporal
hold-out (train 2024 → test 2025), and leave-one-school-out (LOSO) CV.

What required iteration here:
- The CV strategy evolved: the researcher identified that standard k-fold leaks
  school-identity signal; GroupKFold by school section was added after the first run
- Threshold tuning (0.56 for RF) emerged from examining the precision–recall trade-off
  together — the researcher decided that recall (catching at-risk students) mattered
  more than precision for the intervention use-case
- SHAP was added in a later session after the reviewer asked for interpretability
  evidence; the TreeExplainer summary plot and beeswarm layout were refined
  iteratively against the paper's figure requirements
- XGBoost's `scale_pos_weight` direction (majority ÷ minority, not the reverse) was
  caught and corrected through collaborative code review

### `run_deidentification.py` — Privacy-preserving anonymisation
Replaces student names and roll numbers with deterministic SHA-256 IDs
(`STU_` + 10-char hex) across 12 CSV files for public Zenodo release.

What required iteration here:
- The initial implementation hashed `Roll_No` as-is; a later session discovered that
  processed files stored roll numbers as floats ("1.0") while raw files stored them
  as integers ("1"), producing different hashes for the same student.  A `_norm_roll`
  normalisation step was added after this was caught by cross-file ID mismatch checks
- OHS raw files had no `year` column, so a secondary position-based lookup was built
  to resolve IDs from the processed-file mapping — this was an edge case the
  researcher surfaced from domain knowledge ("OHS only published one year at a time")
- The private mapping table (`data/id_mapping/`) is git-ignored; the script enforces
  this separation explicitly rather than relying on the caller to remember it

---

## Repository layout

```
.
├── README.md
├── CITATION.cff         # citation metadata (GitHub "Cite this repository")
├── requirements.txt
├── data/README.md        # where to get the data and the expected layout (no data committed)
└── scripts/
    ├── consolidate_and_clean.py
    ├── run_deidentification.py
    └── run_module_a.py
```

## Data

No student data is committed. The de-identified dataset is on Zenodo
(https://doi.org/10.5281/zenodo.21761209). See [`data/README.md`](data/README.md) for
the folder layout the scripts expect and which steps need the original (non-public) records.

## Setup

Python 3.10+.

```bash
python3 -m venv venv
source venv/bin/activate       # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### Run order

```bash
python scripts/consolidate_and_clean.py   # → data/processed/combined_consolidated.csv  (needs raw records)
python scripts/run_deidentification.py    # → data/deidentified/                        (needs raw records)
python scripts/run_module_a.py            # → outputs/module_a/
```
