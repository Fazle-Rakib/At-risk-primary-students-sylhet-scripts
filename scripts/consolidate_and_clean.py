"""
Data Consolidation, Cleaning & Feature Engineering
Promotional Research Grant 2025-26

Reads per-school raw CSVs for 9 Sylhet schools, merges half-yearly (HY) and
annual exam records per student, encodes behavioural grades, normalises subject
marks to percentages, and engineers a set of academic and contextual features.

Outputs:
  data/processed/combined_consolidated.csv  — 9-school combined dataset
  data/processed/ohs_consolidated.csv       — OHS-only slice (backward compat)
  data/processed/merge_errors.log           — students with no HY match

Steps:
  1. Parse teacher features for each school (from Excel / CSV rosters)
  2. Load and align raw CSVs (add year/Section stubs where absent)
  3. Merge HY + Annual on [school, year, class_level, Section, Roll_No, Student_Name]
  4. Encode Behaviour (Good=3, Fair=2, Poor=1)
  5. Normalise marks to percentages (TM / HM * 100)
  6. Engineer: Academic Velocity, Subject Disparity, Merit Shift, GPA Trajectory,
               Class_Size, Teacher_Student_Ratio, Section_Avg_GPA,
               pass_rate, fail_rate, at_risk_label

Run: python scripts/consolidate_and_clean.py
"""

import os
import re
from datetime import datetime

import numpy as np
import openpyxl
import pandas as pd

# ── Paths ─────────────────────────────────────────────────────────────────────

BASE_DIR = os.path.join(os.path.dirname(__file__), "..")

def _raw(filename):
    return os.path.join(BASE_DIR, "data", "raw_extracted", filename)

def _school(folder, filename):
    return os.path.join(BASE_DIR, "data", folder, filename)

OHS_RAW_PATH    = _raw("ohs_all_raw.csv")
BBS_RAW_PATH    = _raw("bbs_all_raw.csv")
UDS_RAW_PATH    = _raw("udayan_all_raw.csv")
BTRI_RAW_PATH   = _raw("btri_all_raw.csv")
VHS_RAW_PATH    = _raw("victoria_all_raw.csv")
SGPHS_RAW_PATH  = _raw("sgphs_all_raw.csv")
AGHS_RAW_PATH   = _raw("aghs_all_raw.csv")
SJIS_RAW_PATH   = _raw("sjis_all_raw.csv")
SUSC_RAW_PATH   = _raw("susc_all_raw.csv")

OHS_TEACHER_XLS  = _school("Osmani High School",                              "teachers.xlsx")
BBS_TEACHER_XLS  = _school("Bangladesh_Bank_School_Sylhet",                   "teachers.xlsx")
UDS_TEACHER_XLS  = _school("Sylhet_Udayan_School",                            "teachers_udayan.xlsx")
BTRI_TEACHER_XLS = _school("Bangladesh_Tea_Research_Institute_High_School",   "teachers_btrihs.xlsx")
VHS_TEACHER_XLS  = _school("Victoria_High_School_Sreemangal",                 "teachers_victoriahs.xlsx")
SGPHS_TEACHER_XLS= _school("Sylhet_Government_Pilot_High_School",             "teachers.xlsx")
AGHS_TEACHER_XLS = _school("Govt_Agragami_Girls_High_School",                 "teachers.xlsx")
SJIS_TEACHER_XLS = _school("Shahjalal_Jamia_Islamia_School_and_College",      "teachers.xlsx")
SUSC_TEACHER_CSV = _raw("susc_teachers_clean.csv")

OUT_DIR           = os.path.join(BASE_DIR, "data", "processed")
OHS_OUT_PATH      = os.path.join(OUT_DIR, "ohs_consolidated.csv")
COMBINED_OUT_PATH = os.path.join(OUT_DIR, "combined_consolidated.csv")
LOG_PATH          = os.path.join(OUT_DIR, "merge_errors.log")

# ── Constants ─────────────────────────────────────────────────────────────────

BEHAVIOUR_MAP = {"Good": 3, "Fair": 2, "Poor": 1}
STEM_SUBJECTS = {"mathematics", "math", "science", "physics",
                 "chemistry", "biology", "computer"}
STEM_DEGREES  = re.compile(r'\b(m\.?sc|b\.?sc|m\.?s\b|b\.?s\b)\b', re.IGNORECASE)
REF_DATE      = datetime(2026, 7, 15)   # anchor for computing experience from joining date


# ── 1. TEACHER FEATURES ───────────────────────────────────────────────────────

def _parse_exp_string(exp_str) -> float:
    """Extract years from strings like '27 Years in Teaching', '16 Years'."""
    if not exp_str or str(exp_str).strip() in ("", "-", "None"):
        return np.nan
    m = re.search(r'(\d+)', str(exp_str))
    return int(m.group(1)) if m else np.nan


def _exp_from_joining(joining_str) -> float:
    """Compute years of experience from a joining date string ('10 Jun, 2010')."""
    if not joining_str or str(joining_str).strip() in ("", "-", "None"):
        return np.nan
    for fmt in ("%d %b, %Y", "%d %B, %Y"):
        try:
            dt = datetime.strptime(str(joining_str).strip(), fmt)
            return max(0, (REF_DATE - dt).days // 365)
        except ValueError:
            pass
    return np.nan


def build_teacher_features(teacher_xlsx_path: str) -> dict:
    """Parse a Pathshala-format teacher roster Excel file → feature dict."""
    wb = openpyxl.load_workbook(teacher_xlsx_path, data_only=True)
    ws = wb.active
    rows    = list(ws.iter_rows(values_only=True))
    headers = [str(h).lower().strip() if h else "" for h in rows[0]]
    teachers = [dict(zip(headers, r)) for r in rows[1:]]

    stem_teachers    = 0
    experience_years = []

    for t in teachers:
        qual     = str(t.get("qualification") or "")
        interest = str(t.get("interest")      or "")
        exp_raw  = t.get("experience")
        join_raw = t.get("joining_date")

        # Experience: explicit string first, fall back to joining-date computation
        exp = _parse_exp_string(exp_raw)
        if np.isnan(exp):
            exp = _exp_from_joining(join_raw)
        if not np.isnan(exp):
            experience_years.append(exp)

        has_stem_degree   = bool(STEM_DEGREES.search(qual))
        teaches_stem_subj = any(s in interest.lower() for s in STEM_SUBJECTS)
        if has_stem_degree and teaches_stem_subj:
            stem_teachers += 1

    return {
        "total_teachers":         len(teachers),
        "stem_teacher_count":     stem_teachers,
        "teacher_stem_match":     int(stem_teachers > 0),
        "avg_teacher_experience": round(np.mean(experience_years), 1) if experience_years else np.nan,
    }


def build_susc_teacher_features(teacher_csv_path: str) -> dict:
    """SUSC teacher features from CSV (no joining_date → experience = NaN)."""
    df = pd.read_csv(teacher_csv_path)
    return {
        "total_teachers":         len(df),
        "stem_teacher_count":     int(df["is_stem"].sum()),
        "teacher_stem_match":     int(df["is_stem"].any()),
        "avg_teacher_experience": np.nan,   # no joining/experience data in source image
    }


# ── 2. LOAD & ALIGN ───────────────────────────────────────────────────────────

def _aghs_post(df: pd.DataFrame) -> pd.DataFrame:
    # Class 4 2024 HY data exists but the Annual was never published — exclude
    # to keep every student paired (HY + Annual) in the final dataset.
    return df[~((df["class_level"] == 4) & (df["year"] == 2024) &
                (df["exam_type"] == "half_yearly"))]


def _susc_post(df: pd.DataFrame) -> pd.DataFrame:
    df = df[df["class_level"] != 0]   # Nursery is out of scope (Classes 1–5 only)
    return df.drop(columns=["Attendance_Days", "Attendance_Present", "Attendance_Pct"],
                   errors="ignore")   # SUSC-unique columns with no equivalent elsewhere


# Config table: (school_name, raw_csv_path, default_year, default_section, post_fn)
# default_year / default_section are only applied when that column is absent from the file.
# Section is already "Day"/"Morning" in SGPHS/AGHS and "Section A/B/C/D" in SJIS —
# those schools pass None so the existing values are preserved.
_SCHOOL_RAW_CFG = [
    ("OHS",   OHS_RAW_PATH,  2025, "NA",           None),        # single-year file, no section
    ("BBS",   BBS_RAW_PATH,  None, "No Section",   None),
    ("UDS",   UDS_RAW_PATH,  None, "No Section",   None),
    ("BTRI",  BTRI_RAW_PATH, None, "No Section",   None),
    ("VHS",   VHS_RAW_PATH,  None, "No Section",   None),
    ("SGPHS", SGPHS_RAW_PATH,None, None,            None),
    ("AGHS",  AGHS_RAW_PATH, None, None,            _aghs_post),
    ("SJIS",  SJIS_RAW_PATH, None, None,            None),        # Class Five uses A/C/D only
    ("SUSC",  SUSC_RAW_PATH, None, None,            _susc_post),
]


def load_and_align() -> pd.DataFrame:
    """Load all 9 schools' raw CSVs and align to a uniform schema."""
    frames = []
    for school, path, default_year, default_section, post_fn in _SCHOOL_RAW_CFG:
        if not os.path.exists(path):
            print(f"  [WARN] {school} raw CSV not found: {path}")
            continue
        df = pd.read_csv(path, dtype={"Roll_No": str})
        df["Roll_No"]      = df["Roll_No"].astype(str).str.strip()
        df["Student_Name"] = df["Student_Name"].astype(str).str.strip().str.upper()
        if default_year is not None and "year" not in df.columns:
            df["year"] = default_year
        if default_section is not None and "Section" not in df.columns:
            df["Section"] = default_section
        if post_fn is not None:
            df = post_fn(df)
        frames.append(df)
        print(f"  {school}: {len(df)} rows loaded")

    if not frames:
        raise FileNotFoundError("No raw CSVs found. Run the extraction scripts first.")

    combined = pd.concat(frames, ignore_index=True)
    combined["year"] = combined["year"].fillna(2025).astype(int)
    return combined


# ── 3. CONSOLIDATE HY + ANNUAL ────────────────────────────────────────────────

# Section is a merge key for schools where Roll_No restarts per section (BBS, SGPHS,
# AGHS, SJIS).  OHS uses Section="NA" as a uniform stub — works in both cases.
MERGE_KEYS = ["school", "year", "class_level", "Section", "Roll_No", "Student_Name"]


def consolidate_student_records(df: pd.DataFrame, log_path: str) -> pd.DataFrame:
    df_annual = df[df["exam_type"] == "annual"].copy()
    df_hy     = df[df["exam_type"] == "half_yearly"].copy()

    subj_cols   = [c for c in df_annual.columns
                   if c.endswith("_TM") or c.endswith("_HM") or c.endswith("_GP")]
    scalar_cols = ["Total_Marks", "GPA", "Grade", "Merit_Section", "Merit_Class"]

    fin_rename = {c: f"{c}_FIN" for c in subj_cols + scalar_cols if c in df_annual.columns}
    hy_rename  = {c: f"{c}_HY"  for c in subj_cols + scalar_cols if c in df_hy.columns}

    ann    = df_annual.drop(columns=["exam_type"]).rename(columns=fin_rename)
    hy     = df_hy.drop(columns=["exam_type"], errors="ignore").rename(columns=hy_rename)
    merged = pd.merge(ann, hy, on=MERGE_KEYS, how="left", suffixes=("", "_dup"))
    merged = merged[[c for c in merged.columns if not c.endswith("_dup")]]

    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    with open(log_path, "w") as f:
        if "GPA_HY" in merged.columns:
            no_hy = merged[merged["GPA_HY"].isna()][
                ["school", "year", "class_level", "Section", "Roll_No", "Student_Name"]]
            if len(no_hy):
                f.write("Students in Annual with no matching Half-Yearly record:\n")
                f.write(no_hy.to_string(index=False) + "\n")
                print(f"  [WARN] {len(no_hy)} students have no HY match — see {log_path}")
            else:
                f.write("No merge errors.\n")
                print("  [OK] All annual students matched to half-yearly records.")
    return merged


# ── 4. CLEAN & ENCODE ─────────────────────────────────────────────────────────

def clean_and_encode(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    if "Behaviour" in df.columns:
        df["Behaviour_encoded"] = df["Behaviour"].map(BEHAVIOUR_MAP).fillna(3).astype(int)

    mark_cols = [c for c in df.columns
                 if c.endswith(("_TM_FIN", "_HM_FIN", "_TM_HY", "_HM_HY",
                                "_GP_FIN", "_GP_HY"))]
    df[mark_cols] = df[mark_cols].apply(pd.to_numeric, errors="coerce")

    scalar_cols = [c for c in ["GPA_FIN", "GPA_HY", "Total_Marks_FIN", "Total_Marks_HY",
                               "Merit_Section_FIN", "Merit_Section_HY",
                               "Merit_Class_FIN",   "Merit_Class_HY"] if c in df.columns]
    df[scalar_cols] = df[scalar_cols].apply(pd.to_numeric, errors="coerce")

    def _pct(tm_col, hm_col):
        # "HM" in source files is the highest mark obtained in the cohort, not full marks
        # (verified: HM == cohort max TM in 89–100% of file-subject groups).
        # In VHS 2025 Cl3-5, combined two-paper TM can exceed single-paper HM giving Pct > 100.
        # Guard: denominator = max(HM, cohort max TM) so the resulting Pct is always ≤ 100.
        cohort_max = df.groupby(["school", "year", "class_level"])[tm_col].transform("max")
        denom = df[hm_col].where(df[hm_col] >= cohort_max, cohort_max)
        return np.where(denom.notna() & (denom > 0),
                        (df[tm_col] / denom * 100).round(2), np.nan)

    pct_new = {}
    for col in df.columns:
        if col.endswith("_TM_FIN"):
            hm_col = f"{col[:-7]}_HM_FIN"
            if hm_col in df.columns:
                pct_new[f"{col[:-7]}_Pct_FIN"] = _pct(col, hm_col)
        elif col.endswith("_TM_HY"):
            hm_col = f"{col[:-6]}_HM_HY"
            if hm_col in df.columns:
                pct_new[f"{col[:-6]}_Pct_HY"] = _pct(col, hm_col)

    if pct_new:
        df = pd.concat([df, pd.DataFrame(pct_new, index=df.index)], axis=1)
    return df


# ── 5. FEATURE ENGINEERING ────────────────────────────────────────────────────

def engineer_features(df: pd.DataFrame, teacher_features_by_school: dict) -> pd.DataFrame:
    df = df.copy()
    new_cols = {}

    pct_fin_cols = [c for c in df.columns if c.endswith("_Pct_FIN")]

    # Academic Velocity per subject: how much did the student improve from HY to Final?
    for fin_col in pct_fin_cols:
        subj_base = fin_col[:-8]
        hy_col = f"{subj_base}_Pct_HY"
        if hy_col in df.columns:
            new_cols[f"{subj_base}_Velocity"] = (df[fin_col] - df[hy_col]).round(2)

    # Subject Disparity: row-wise std dev of final subject percentages
    new_cols["Subject_Disparity"] = (
        df[pct_fin_cols].std(axis=1, skipna=True).round(2) if pct_fin_cols else np.nan)

    # Merit Shift: positive = climbed in class ranking from HY to Final
    if "Merit_Section_HY" in df.columns and "Merit_Section_FIN" in df.columns:
        new_cols["Merit_Shift"] = (df["Merit_Section_HY"] - df["Merit_Section_FIN"]).round(0)

    if "GPA_FIN" in df.columns and "GPA_HY" in df.columns:
        new_cols["GPA_Trajectory"] = (df["GPA_FIN"] - df["GPA_HY"]).round(2)

    # School-level teacher features (broadcast to every student row)
    teacher_col_map = {
        "total_teachers":         "Total_Teachers",
        "stem_teacher_count":     "STEM_Teacher_Count",
        "teacher_stem_match":     "Teacher_STEM_Match",
        "avg_teacher_experience": "Avg_Teacher_Experience",
    }
    for feat, col_name in teacher_col_map.items():
        new_cols[col_name] = df["school"].map(
            {s: tf[feat] for s, tf in teacher_features_by_school.items()}).values

    # Section-level class size (denominator for TSR)
    section_sizes = df.groupby(
        ["school", "year", "class_level", "Section"])["Roll_No"].transform("count")
    new_cols["Class_Size"] = section_sizes.values
    new_cols["Teacher_Student_Ratio"] = (
        section_sizes / df["school"].map(
            {s: tf["total_teachers"] for s, tf in teacher_features_by_school.items()})
    ).round(3).values

    if "GPA_FIN" in df.columns:
        new_cols["Section_Avg_GPA"] = df.groupby(
            ["school", "year", "class_level", "Section"])["GPA_FIN"].transform("mean").round(2).values

        group_keys = ["school", "year", "class_level"]
        new_cols["pass_rate"] = df.groupby(group_keys)["GPA_FIN"].transform(
            lambda x: (x >= 2.0).mean()).round(3).values
        new_cols["fail_rate"] = df.groupby(group_keys)["GPA_FIN"].transform(
            lambda x: (x < 2.0).mean()).round(3).values
        new_cols["at_risk_label"] = (
            pd.to_numeric(df["GPA_FIN"], errors="coerce") < 2.0).astype(int).values

    return pd.concat([df, pd.DataFrame(new_cols, index=df.index)], axis=1)


# ── 6. COLUMN ORDERING ────────────────────────────────────────────────────────

def reorder_columns(df: pd.DataFrame) -> pd.DataFrame:
    priority = [
        "school", "year", "class_level", "Section",
        "Roll_No", "Student_Name", "Behaviour", "Behaviour_encoded",
        "GPA_FIN", "GPA_HY", "GPA_Trajectory", "Grade_FIN", "Grade_HY",
        "Total_Marks_FIN", "Total_Marks_HY",
        "Merit_Section_FIN", "Merit_Section_HY", "Merit_Shift",
        "Merit_Class_FIN",   "Merit_Class_HY",
        "Subject_Disparity", "at_risk_label",
        "Class_Size", "Section_Avg_GPA", "pass_rate", "fail_rate",
        "Total_Teachers", "STEM_Teacher_Count", "Teacher_STEM_Match",
        "Avg_Teacher_Experience", "Teacher_Student_Ratio",
    ]
    existing = [c for c in priority if c in df.columns]
    rest     = [c for c in df.columns if c not in existing]
    return df[existing + rest]


# ── Teacher source config (references functions above) ────────────────────────

_TEACHER_CFG = [
    ("OHS",   OHS_TEACHER_XLS,  build_teacher_features),
    ("BBS",   BBS_TEACHER_XLS,  build_teacher_features),
    ("UDS",   UDS_TEACHER_XLS,  build_teacher_features),
    ("BTRI",  BTRI_TEACHER_XLS, build_teacher_features),
    ("VHS",   VHS_TEACHER_XLS,  build_teacher_features),
    ("SGPHS", SGPHS_TEACHER_XLS,build_teacher_features),
    ("AGHS",  AGHS_TEACHER_XLS, build_teacher_features),
    ("SJIS",  SJIS_TEACHER_XLS, build_teacher_features),
    ("SUSC",  SUSC_TEACHER_CSV, build_susc_teacher_features),
]


# ── MAIN ──────────────────────────────────────────────────────────────────────

def main():
    print("Step 1: Parsing teacher features...")
    teacher_features_by_school = {}
    for school, path, fn in _TEACHER_CFG:
        tf = fn(path)
        teacher_features_by_school[school] = tf
        print(f"  {school:<6} — total: {tf['total_teachers']}, "
              f"STEM: {tf['stem_teacher_count']}, "
              f"avg exp: {tf['avg_teacher_experience']} yrs")

    print("\nStep 2: Loading raw extracts...")
    df_raw = load_and_align()
    print(f"  Combined raw rows: {len(df_raw)}")

    print("\nStep 3: Consolidating HY + Annual...")
    df = consolidate_student_records(df_raw, LOG_PATH)
    print(f"  Merged rows: {len(df)}")

    print("\nStep 4: Cleaning and encoding...")
    df = clean_and_encode(df)

    print("\nStep 5: Engineering features...")
    df = engineer_features(df, teacher_features_by_school)
    df = reorder_columns(df)

    os.makedirs(OUT_DIR, exist_ok=True)

    df.to_csv(COMBINED_OUT_PATH, index=False)
    print(f"\n{'='*60}")
    print(f"Combined output : {COMBINED_OUT_PATH}")
    print(f"Rows: {len(df)} | Columns: {len(df.columns)}")

    df_ohs = df[df["school"] == "OHS"].copy()
    df_ohs.to_csv(OHS_OUT_PATH, index=False)
    print(f"\nOHS-only output : {OHS_OUT_PATH}")
    print(f"Rows: {len(df_ohs)} | Columns: {len(df_ohs.columns)}")

    print("\n--- Validation Summary ---")
    print("\nat_risk_label by school:")
    print(df.groupby("school")["at_risk_label"].value_counts().to_string())
    if "GPA_FIN" in df.columns:
        print("\nGPA_FIN stats by school + class:")
        print(df.groupby(["school", "year", "class_level"])["GPA_FIN"]
              .agg(["count", "mean", "min", "max"]).round(2).to_string())
    print("\nSection distribution:")
    print(df.groupby(["school", "Section"]).size().to_string())
    nulls = df[["GPA_FIN", "GPA_HY", "at_risk_label",
                "Subject_Disparity", "Teacher_STEM_Match"]].isnull().sum()
    print(f"\nNull counts in key columns:\n{nulls.to_string()}")


if __name__ == "__main__":
    main()
