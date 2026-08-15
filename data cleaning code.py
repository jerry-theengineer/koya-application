import pandas as pd
import numpy as np
import re
from pathlib import Path


# ============================================================
# CONFIG
# ============================================================

INPUT_FILE = Path("Cohort 3 Assessment — Task 1 Leads (messy).csv")
OUTPUT_DIR = Path("output")

OUTPUT_DIR.mkdir(exist_ok=True)


# ============================================================
# 1. LOAD RAW DATA
# ============================================================

print("Loading dataset...")

df = pd.read_csv(
    INPUT_FILE,
    dtype=str,              # keep raw values as strings initially
    keep_default_na=True
)

print(f"Raw shape: {df.shape}")


# ============================================================
# 2. STANDARDIZE COLUMN NAMES
# ============================================================

df.columns = (
    df.columns
    .str.strip()
    .str.lower()
    .str.replace(" ", "_", regex=False)
)

expected_columns = [
    "lead_id",
    "created",
    "name",
    "email",
    "company",
    "employees",
    "website",
    "title",
    "source",
    "monthly_budget",
    "notes"
]

missing_columns = set(expected_columns) - set(df.columns)

if missing_columns:
    raise ValueError(
        f"Missing expected columns: {missing_columns}"
    )


# ============================================================
# 3. CLEAN WHITESPACE
# ============================================================

text_columns = [
    "lead_id",
    "created",
    "name",
    "email",
    "company",
    "employees",
    "website",
    "title",
    "source",
    "monthly_budget",
    "notes"
]

for col in text_columns:
    df[col] = (
        df[col]
        .astype("string")
        .str.strip()
    )

# Convert empty strings to missing values
df[text_columns] = df[text_columns].replace(
    r"^\s*$",
    pd.NA,
    regex=True
)


# ============================================================
# 4. FLAG COMPLETELY EMPTY ROWS
# ============================================================

df["empty_row_flag"] = df[text_columns].isna().all(axis=1)

print(
    f"Empty rows detected: "
    f"{df['empty_row_flag'].sum()}"
)

df = df[~df["empty_row_flag"]].copy()


# ============================================================
# 5. FLAG REPEATED HEADER ROWS
# ============================================================

df["repeated_header_flag"] = (
    df["lead_id"]
    .fillna("")
    .str.lower()
    .eq("header")
)

print(
    f"Repeated header rows: "
    f"{df['repeated_header_flag'].sum()}"
)

df = df[~df["repeated_header_flag"]].copy()


# ============================================================
# 6. EMAIL NORMALIZATION + VALIDATION
# ============================================================

def normalize_email(value):
    """
    Normalize common harmless formatting variations.
    Never invent missing information.
    """
    if pd.isna(value):
        return pd.NA

    value = str(value).strip().lower()

    # Common notation used in the dataset
    value = value.replace("[at]", "@")

    return value


def validate_email(value):
    """
    Basic structural email validation.
    """
    if pd.isna(value):
        return False

    pattern = r"^[^@\s]+@[^@\s]+\.[^@\s]+$"

    return bool(re.match(pattern, str(value)))


df["email"] = df["email"].apply(normalize_email)

df["email_valid"] = df["email"].apply(validate_email)


# ============================================================
# 7. DATE NORMALIZATION
# ============================================================

df["created_at"] = pd.to_datetime(
    df["created"],
    errors="coerce"
)

df["date_parse_failed"] = (
    df["created"].notna()
    & df["created_at"].isna()
)

# ============================================================
# 8. EMPLOYEE PARSING
# ============================================================

def parse_employees(value):
    """
    Convert employee values such as:

        20
        35-55
        70+
        ~41
        19+

    into:

        employees_min
        employees_max
        employees_estimate
    """

    if pd.isna(value):
        return pd.Series({
            "employees_min": np.nan,
            "employees_max": np.nan,
            "employees_estimate": np.nan
        })

    text = str(value).strip().lower()

    # Extract all numbers
    numbers = re.findall(
        r"\d+(?:\.\d+)?",
        text
    )

    if not numbers:
        return pd.Series({
            "employees_min": np.nan,
            "employees_max": np.nan,
            "employees_estimate": np.nan
        })

    numbers = [float(n) for n in numbers]

    # Range: e.g. 35-55
    if len(numbers) >= 2:

        minimum = numbers[0]
        maximum = numbers[1]

        return pd.Series({
            "employees_min": minimum,
            "employees_max": maximum,
            "employees_estimate": (minimum + maximum) / 2
        })

    # Single value: 20, ~41, 70+, etc.
    number = numbers[0]

    return pd.Series({
        "employees_min": number,
        "employees_max": number,
        "employees_estimate": number
    })


# Apply parser
employee_data = df["employees"].apply(parse_employees)

# Add the generated columns
df[
    [
        "employees_min",
        "employees_max",
        "employees_estimate"
    ]
] = employee_data

# ============================================================
# 9. BUDGET PARSING
# ============================================================

def parse_budget(value):
    """
    Convert budget values such as:

        $8,000/mo
        8k
        $6-8k
        500
        TBD
        depends

    into:

        budget_min
        budget_max
        budget_estimate
        budget_known
    """

    # Missing value
    if pd.isna(value):
        return pd.Series({
            "budget_min": np.nan,
            "budget_max": np.nan,
            "budget_estimate": np.nan,
            "budget_known": False
        })

    text = str(value).strip().lower()

    # Unknown budget
    if text in {"", "tbd", "depends", "unknown", "n/a", "na"}:
        return pd.Series({
            "budget_min": np.nan,
            "budget_max": np.nan,
            "budget_estimate": np.nan,
            "budget_known": False
        })

    # Remove currency symbols and commas
    cleaned = (
        text
        .replace("$", "")
        .replace(",", "")
    )

    # Extract numbers
    numbers = re.findall(
        r"\d+(?:\.\d+)?",
        cleaned
    )

    if not numbers:
        return pd.Series({
            "budget_min": np.nan,
            "budget_max": np.nan,
            "budget_estimate": np.nan,
            "budget_known": False
        })

    numbers = [float(n) for n in numbers]

    # Handle "8k", "6-8k", etc.
    if "k" in cleaned:
        numbers = [
            number * 1000
            for number in numbers
        ]

    # Single budget
    if len(numbers) == 1:

        budget = numbers[0]

        return pd.Series({
            "budget_min": budget,
            "budget_max": budget,
            "budget_estimate": budget,
            "budget_known": True
        })

    # Budget range
    minimum = numbers[0]
    maximum = numbers[1]

    return pd.Series({
        "budget_min": minimum,
        "budget_max": maximum,
        "budget_estimate": (minimum + maximum) / 2,
        "budget_known": True
    })


# Apply parser
budget_data = df["monthly_budget"].apply(parse_budget)

# Add generated columns
df[
    [
        "budget_min",
        "budget_max",
        "budget_estimate",
        "budget_known"
    ]
] = budget_data


# ============================================================
# 10. WEBSITE NORMALIZATION
# ============================================================

def normalize_website(value):
    if pd.isna(value):
        return pd.NA

    value = str(value).strip().lower()

    if not value:
        return pd.NA

    if not value.startswith(
        ("http://", "https://")
    ):
        value = "https://" + value

    return value


df["website_normalized"] = (
    df["website"]
    .apply(normalize_website)
)


# ============================================================
# 11. DETECT EXACT DUPLICATES
# ============================================================

df["exact_duplicate_flag"] = (
    df.duplicated(
        keep="first"
    )
)


# ============================================================
# 12. DETECT DUPLICATES USING EMAIL + COMPANY
# ============================================================

df["duplicate_key"] = (
    df["email"]
    .fillna("")
    .str.lower()
    .str.strip()
    + "|"
    +
    df["company"]
    .fillna("")
    .str.lower()
    .str.strip()
)

# Don't classify completely empty keys as duplicates
valid_duplicate_key = (
    df["email"].notna()
    |
    df["company"].notna()
)

df["email_company_duplicate_flag"] = False

df.loc[
    valid_duplicate_key,
    "email_company_duplicate_flag"
] = (
    df.loc[
        valid_duplicate_key,
        "duplicate_key"
    ].duplicated(keep="first")
)

df["duplicate_flag"] = (
    df["exact_duplicate_flag"]
    |
    df["email_company_duplicate_flag"]
)


# ============================================================
# 13. JUNK / SPAM DETECTION
# ============================================================

junk_patterns = [
    r"you have won.*click here",
    r"cheap smm panel",
    r"buy followers",
    r"test test ignore",
    r"qa test entry",
]

junk_regex = "|".join(junk_patterns)

df["junk_flag"] = (
    df["notes"]
    .fillna("")
    .str.lower()
    .str.contains(
        junk_regex,
        regex=True,
        na=False
    )
)


# ============================================================
# 14. NON-BUYER SIGNALS
# ============================================================

non_buyer_patterns = [
    r"not looking to buy",
    r"not a buyer",
    r"not a direct buyer",
    r"developer looking for a role",
    r"are you hiring developers",
    r"student",
    r"university project",
    r"bootcamp grad",
    r"just learning",
    r"newsletter signup",
    r"mostly researching the market"
]

non_buyer_regex = "|".join(
    non_buyer_patterns
)

df["non_buyer_flag"] = (
    df["notes"]
    .fillna("")
    .str.lower()
    .str.contains(
        non_buyer_regex,
        regex=True,
        na=False
    )
)


# ============================================================
# 15. MISSING CORE DATA
# ============================================================

core_columns = [
    "name",
    "email",
    "company",
    "notes"
]

df["missing_core_fields"] = (
    df[core_columns].isna().sum(axis=1)
)

df["missing_core_data_flag"] = (
    df["missing_core_fields"] >= 3
)


# ============================================================
# 16. DATA QUALITY STATUS
# ============================================================

def determine_quality(row):

    if row["junk_flag"]:
        return "junk"

    if row["duplicate_flag"]:
        return "duplicate"

    if row["missing_core_data_flag"]:
        return "invalid"

    if not row["email_valid"]:
        return "needs_review"

    if row["date_parse_failed"]:
        return "needs_review"

    return "clean"


df["data_quality"] = (
    df.apply(
        determine_quality,
        axis=1
    )
)


# ============================================================
# 17. QUALITY REASON
# ============================================================

def quality_reason(row):

    reasons = []

    if row["junk_flag"]:
        reasons.append("junk_or_spam")

    if row["duplicate_flag"]:
        reasons.append("duplicate")

    if row["missing_core_data_flag"]:
        reasons.append("missing_core_data")

    if not row["email_valid"]:
        reasons.append("invalid_email")

    if row["date_parse_failed"]:
        reasons.append("invalid_date")

    if not reasons:
        return "none"

    return "; ".join(reasons)


df["quality_reason"] = (
    df.apply(
        quality_reason,
        axis=1
    )
)


# ============================================================
# 18. SAVE OUTPUTS
# ============================================================

# Clean usable leads
clean_leads = df[
    df["data_quality"].isin(
        ["clean", "needs_review"]
    )
].copy()

# Data quality report
quality_report = df[
    df["data_quality"] != "clean"
].copy()


clean_leads.to_csv(
    OUTPUT_DIR / "clean_leads.csv",
    index=False
)

quality_report.to_csv(
    OUTPUT_DIR / "data_quality_report.csv",
    index=False
)

# Full processed dataset with all flags
df.to_csv(
    OUTPUT_DIR / "processed_leads.csv",
    index=False
)


# ============================================================
# 19. SUMMARY
# ============================================================

print("\n========== DATA QUALITY SUMMARY ==========")

print(
    df["data_quality"]
    .value_counts()
)

print("\nJunk:", df["junk_flag"].sum())
print("Duplicates:", df["duplicate_flag"].sum())
print("Invalid emails:", (~df["email_valid"]).sum())
print(
    "Non-buyers:",
    df["non_buyer_flag"].sum()
)

print(
    "\nClean leads:",
    len(clean_leads)
)

print(
    "\nFiles created:"
)

print(
    OUTPUT_DIR / "clean_leads.csv"
)

print(
    OUTPUT_DIR / "data_quality_report.csv"
)

print(
    OUTPUT_DIR / "processed_leads.csv"
)