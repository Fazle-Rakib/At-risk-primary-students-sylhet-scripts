# Data

No student data is included in this repository.

The de-identified dataset used in the paper is published on Zenodo:
https://doi.org/10.5281/zenodo.21761209

The scripts expect this layout (relative to the repository root):

```
data/
  raw_extracted/      <school>_all_raw.csv (× 9), susc_teachers_clean.csv
  <School_Name>/      teachers*.xlsx  (per-school teacher rosters)
  processed/          written by consolidate_and_clean.py
  deidentified/       written by run_deidentification.py
  id_mapping/         PRIVATE — written by run_deidentification.py, never commit
outputs/
  eda/tier_p_features.csv   input to run_module_a.py
  module_a/                 written by run_module_a.py
```

Raw, name-bearing school records are not public. `consolidate_and_clean.py` and
`run_deidentification.py` therefore need the original data and cannot be re-run from
the Zenodo release. `run_module_a.py` is designed to run on the de-identified
`tier_p_features.csv` and `combined_consolidated.csv` from Zenodo once they are
placed at the paths above.
