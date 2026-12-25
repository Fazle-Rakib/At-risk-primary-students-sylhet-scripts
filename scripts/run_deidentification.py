#!/usr/bin/env python3
"""
M2 De-identification — Student Data
Promotional Research Grant 2025-26

Creates de-identified copies of all student-bearing CSVs in data/deidentified/.
Original files are never modified.

Student ID generation:
  student_id = "STU_" + SHA256(school|year|class_level|Section|Roll_No|Student_Name)[:10]
  Roll_No is normalised to an integer string before hashing ("1.0" → "1") so that
  IDs are consistent between processed files (float Roll_No) and raw files (int Roll_No).
  For raw files lacking a 'year' column (OHS), a year-free secondary lookup resolves
  the student_id from the primary processed-file lookup.

Outputs:
  data/deidentified/               — de-identified CSVs safe for public release
    combined_consolidated.csv
    ohs_consolidated.csv
    tier_p_features.csv
    raw/
      <school>_all_raw.csv  (× 9 schools)
  data/id_mapping/                 — PRIVATE — git-ignored, contains PII
    student_id_mapping.csv
"""

import hashlib
from pathlib import Path

import pandas as pd

# ── Paths ──────────────────────────────────────────────────────────────────────
ROOT       = Path(__file__).resolve().parent.parent
PROC_DIR   = ROOT / "data" / "processed"
RAW_DIR    = ROOT / "data" / "raw_extracted"
EDA_DIR    = ROOT / "outputs" / "eda"
DEID_DIR   = ROOT / "data" / "deidentified"
DEID_RAW   = DEID_DIR / "raw"
MAP_DIR    = ROOT / "data" / "id_mapping"

DEID_DIR.mkdir(parents=True, exist_ok=True)
DEID_RAW.mkdir(parents=True, exist_ok=True)
MAP_DIR.mkdir(parents=True, exist_ok=True)

# ── Gitignore the mapping directory (contains PII) ────────────────────────────
gitignore_path = MAP_DIR / ".gitignore"
if not gitignore_path.exists():
    gitignore_path.write_text("# This folder contains PII mappings — never commit\n*\n")


# ── Key-field helpers ─────────────────────────────────────────────────────────
def _norm_roll(val) -> str:
    """
    Normalise Roll_No before hashing.
    Float values are truncated to integer (1.0 → "1") so that IDs are consistent
    between processed files (which store Roll_No as float) and raw files (int).
    NaN / None → "NaN".  Non-numeric strings pass through unchanged.
    """
    if val is None:
        return "NaN"
    if isinstance(val, float):
        return "NaN" if pd.isna(val) else str(int(val))
    try:
        return str(int(float(str(val))))
    except (ValueError, TypeError):
        return str(val)


def _norm_field(val) -> str:
    """Normalise a string field (Section, year) to a consistent hash input."""
    if val is None:
        return "NaN"
    if isinstance(val, float) and pd.isna(val):
        return "NaN"
    return str(val)


# ── ID generation ─────────────────────────────────────────────────────────────
def make_student_id(school, year, class_level, section, roll_no, name) -> str:
    """
    Stable, deterministic student ID.
    All key fields must already be normalised strings when passed in.
    """
    raw = f"{school}|{year}|{class_level}|{section}|{roll_no}|{name}"
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()
    return f"STU_{digest[:10].upper()}"


def add_student_id(df: pd.DataFrame) -> pd.DataFrame:
    """
    Adds a 'student_id' column derived from the natural key + Student_Name.
    Roll_No is normalised to int-string; Section / year NaN → "NaN".
    """
    df = df.copy()
    df["student_id"] = [
        make_student_id(
            str(row.school),
            _norm_field(getattr(row, "year", None)),
            str(row.class_level),
            _norm_field(getattr(row, "Section", None)),
            _norm_roll(getattr(row, "Roll_No", None)),
            str(row.Student_Name),
        )
        for row in df.itertuples(index=False)
    ]
    return df


def deidentify(df: pd.DataFrame, name_col: str = "Student_Name") -> pd.DataFrame:
    """Replaces Student_Name with student_id; positions student_id as the first column."""
    df = add_student_id(df)
    df = df.drop(columns=[name_col])
    cols = ["student_id"] + [c for c in df.columns if c != "student_id"]
    return df[cols]


# ── Build master ID mapping from a processed file ─────────────────────────────
def build_master_mapping(df: pd.DataFrame) -> pd.DataFrame:
    """
    Creates the PII mapping table.
    Columns: student_id, school, year, class_level, Section, Roll_No, Student_Name
    """
    df = add_student_id(df)
    mapping = df[["student_id", "school", "year", "class_level",
                  "Section", "Roll_No", "Student_Name"]].drop_duplicates()
    return mapping


# ── Per-file helpers ──────────────────────────────────────────────────────────
def process_primary(src: Path, dst: Path, mapping_rows: list) -> pd.DataFrame:
    """De-identify a processed file that has Student_Name."""
    df = pd.read_csv(src)
    if "Student_Name" not in df.columns:
        print(f"  [skip] No Student_Name in {src.name}")
        return pd.DataFrame()
    mapping_rows.append(build_master_mapping(df))
    out = deidentify(df)
    out.to_csv(dst, index=False)
    print(f"  {src.name} → {dst.relative_to(ROOT)}  "
          f"({len(out)} rows, Student_Name → student_id)")
    return out


def process_raw(src: Path, dst: Path, lookup: dict, lookup_no_year: dict) -> list:
    """
    De-identify a raw file (has annual + half_yearly rows per student).

    Primary lookup:   (school, year, class_level, section, roll, name) → student_id
    Secondary lookup: (school, class_level, section, roll, name) → student_id
      Used as fallback when the raw file has no 'year' column (currently OHS only).
      Guarantees the same student_id as in combined_consolidated for those students.
    """
    df = pd.read_csv(src)
    if "Student_Name" not in df.columns:
        print(f"  [skip] No Student_Name in {src.name}")
        return []

    has_year = "year" in df.columns

    ids = []
    new_entries = []
    for row in df.itertuples(index=False):
        section = _norm_field(getattr(row, "Section", None))
        roll    = _norm_roll(getattr(row, "Roll_No", None))
        year    = _norm_field(getattr(row, "year", None)) if has_year else "NaN"
        name    = str(row.Student_Name)
        school  = str(row.school)
        cl      = str(row.class_level)

        # Primary lookup (exact key including year)
        key = (school, year, cl, section, roll, name)
        sid = lookup.get(key)

        # Secondary lookup: for raw files without a year column, match on the
        # remaining five fields so the student gets the same ID as in consolidated.
        if sid is None and not has_year:
            sid = lookup_no_year.get((school, cl, section, roll, name))
            if sid is not None:
                # Register the year-resolved key so subsequent rows hit primary
                lookup[key] = sid

        if sid is None:
            # Genuinely not in combined_consolidated (HY-only, dropped during merge,
            # or school not included in consolidated).  Generate a fresh stable ID.
            sid = make_student_id(school, year, cl, section, roll, name)
            new_entries.append({
                "student_id": sid, "school": school, "year": year,
                "class_level": cl, "Section": section,
                "Roll_No": roll, "Student_Name": name,
                "note": "raw_only",
            })
            lookup[key] = sid

        ids.append(sid)

    df = df.copy()
    df.insert(0, "student_id", ids)
    df = df.drop(columns=["Student_Name"])
    dst.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(dst, index=False)
    print(f"  {src.name} → {dst.relative_to(ROOT)}  "
          f"({len(df)} rows, {len(new_entries)} raw-only IDs)")
    return new_entries


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    print("=" * 62)
    print("  M2 De-identification — Student Data")
    print("=" * 62)

    mapping_frames = []

    # ── 1. Primary processed files ──────────────────────────────────────────
    print("\n[1] Processing primary analysis files ...")

    proc_targets = [
        (PROC_DIR / "combined_consolidated.csv", DEID_DIR / "combined_consolidated.csv"),
        (PROC_DIR / "ohs_consolidated.csv",      DEID_DIR / "ohs_consolidated.csv"),
        (EDA_DIR  / "tier_p_features.csv",       DEID_DIR / "tier_p_features.csv"),
    ]
    for src, dst in proc_targets:
        if src.exists():
            process_primary(src, dst, mapping_frames)
        else:
            print(f"  [missing] {src}")

    # ── 2. Build master lookups from combined_consolidated ───────────────────
    print("\n[2] Building master student ID lookups ...")
    master_df = pd.read_csv(PROC_DIR / "combined_consolidated.csv")
    master_mapping = build_master_mapping(master_df)
    mapping_frames.append(master_mapping)

    # Primary lookup: full six-field natural key
    lookup: dict = {}
    # Secondary lookup: year-free (for raw files that lack a 'year' column)
    lookup_no_year: dict = {}

    for row in master_mapping.itertuples(index=False):
        section = _norm_field(row.Section)
        roll    = _norm_roll(row.Roll_No)
        year    = _norm_field(row.year)
        school  = str(row.school)
        cl      = str(row.class_level)
        name    = str(row.Student_Name)

        lookup[(school, year, cl, section, roll, name)] = row.student_id
        # Year-free key: only set when there is no conflict (same student, same year)
        nyk = (school, cl, section, roll, name)
        if nyk not in lookup_no_year:
            lookup_no_year[nyk] = row.student_id

    print(f"  Primary lookup:   {len(lookup):,} entries")
    print(f"  Year-free lookup: {len(lookup_no_year):,} entries (fallback for year-less raw files)")

    # ── 3. Raw files ─────────────────────────────────────────────────────────
    print("\n[3] Processing raw extracted files ...")
    raw_files = sorted(RAW_DIR.glob("*_all_raw.csv"))
    all_new_entries = []
    for src in raw_files:
        new = process_raw(src, DEID_RAW / src.name, lookup, lookup_no_year)
        if new:
            all_new_entries.extend(new)

    # ── 4. Save master mapping (PII — goes to id_mapping/, never committed) ─
    print("\n[4] Saving PII mapping file ...")
    all_mapping = pd.concat(mapping_frames, ignore_index=True).drop_duplicates("student_id")
    if all_new_entries:
        extra = pd.DataFrame(all_new_entries)
        all_mapping = pd.concat([all_mapping, extra], ignore_index=True).drop_duplicates("student_id")
    all_mapping = all_mapping.sort_values(["school", "year", "class_level", "Section", "Roll_No"])
    map_out = MAP_DIR / "student_id_mapping.csv"
    all_mapping.to_csv(map_out, index=False)
    print(f"  {map_out.relative_to(ROOT)}: {len(all_mapping):,} unique student IDs")
    print(f"  *** This file contains PII — never commit to git ***")

    # ── 5. README for deidentified folder ────────────────────────────────────
    readme = DEID_DIR / "README.md"
    readme.write_text(
        "# De-identified Student Data\n\n"
        "This directory contains de-identified copies of all student-bearing CSV files.\n"
        "`Student_Name` has been replaced with a stable `student_id` (SHA-256 hash prefix).\n"
        "Roll numbers and all academic/demographic columns are preserved.\n\n"
        "The PII mapping file (`data/id_mapping/student_id_mapping.csv`) is **not** "
        "included here and must never be shared publicly.\n\n"
        "## Files\n"
        "- `combined_consolidated.csv` — primary 9-school analysis dataset\n"
        "- `ohs_consolidated.csv` — OHS-only slice (122 students)\n"
        "- `tier_p_features.csv` — prediction-model features (4,470 students with HY data)\n"
        "- `raw/` — per-school raw extractions with both annual and half_yearly rows\n"
    )

    # ── 6. Verification: spot-check OHS ID consistency ───────────────────────
    print("\n[5] Verifying OHS cross-file ID consistency ...")
    cc_deid   = pd.read_csv(DEID_DIR / "combined_consolidated.csv")
    raw_deid  = pd.read_csv(DEID_RAW / "ohs_all_raw.csv")
    ohs_cc    = set(cc_deid[cc_deid.school == "OHS"]["student_id"])
    # Annual rows in raw
    ohs_raw_annual = set(raw_deid[raw_deid.exam_type == "annual"]["student_id"])
    matched = ohs_cc & ohs_raw_annual
    unmatched = ohs_raw_annual - ohs_cc
    print(f"  OHS students in combined_consolidated:     {len(ohs_cc)}")
    print(f"  OHS annual rows in raw:                    {len(ohs_raw_annual)}")
    print(f"  IDs matched across both files:             {len(matched)}")
    print(f"  Raw-annual IDs not in consolidated:        {len(unmatched)}"
          + (" ✓ (expected 0)" if len(unmatched) == 0 else " ✗ MISMATCH"))

    # ── 7. Summary ──────────────────────────────────────────────────────────
    print("\n" + "=" * 62)
    print("  SUMMARY")
    print("=" * 62)
    print(f"  Total unique student IDs generated: {len(all_mapping):,}")
    print(f"  De-identified output:  data/deidentified/")
    print(f"  PII mapping (private): data/id_mapping/student_id_mapping.csv")
    print(f"  Original files:        untouched")
    print()
    print("  Students by school (from combined_consolidated):")
    school_counts = pd.read_csv(PROC_DIR / "combined_consolidated.csv").groupby("school").size()
    for school, n in school_counts.items():
        print(f"    {school:<8} {n:>5} students")
    print()
    print("✓  De-identification complete.")


if __name__ == "__main__":
    main()
