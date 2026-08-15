import pandas as pd
import re
from pathlib import Path


# ============================================================
# CONFIG
# ============================================================

INPUT_FILE = Path("normalized_leads.csv")
OUTPUT_FILE = Path("leads_with_signals.csv")


# ============================================================
# 1. LOAD DATA
# ============================================================

print("Loading leads...")

df = pd.read_csv(INPUT_FILE)

print(f"Original rows: {len(df)}")


# ============================================================
# 2. REMOVE DUPLICATES
# ============================================================

# We use lead_id first because it should uniquely identify a lead.
# keep="first" means:
#   first occurrence  -> KEEP
#   subsequent copies -> REMOVE

before = len(df)

df = df.drop_duplicates(
    subset=["lead_id"],
    keep="first"
).copy()

removed = before - len(df)

print(f"Duplicate rows removed: {removed}")
print(f"Rows remaining: {len(df)}")


# ============================================================
# 3. KEEP ONLY THE FIELDS WE NEED
# ============================================================

required_columns = [
    "lead_id",
    "name",
    "company",
    "email",
    "budget_estimate",
    "notes"
]

missing = [
    col for col in required_columns
    if col not in df.columns
]

if missing:
    raise ValueError(
        f"Missing columns: {missing}"
    )

df = df[required_columns].copy()


# ============================================================
# 4. CLEAN THE TEXT FIELDS
# ============================================================

text_columns = [
    "lead_id",
    "name",
    "company",
    "email",
    "notes"
]

for column in text_columns:
    df[column] = (
        df[column]
        .astype("string")
        .str.strip()
    )


# ============================================================
# 5. NORMALIZE BUDGET
# ============================================================

def clean_budget(value):

    if pd.isna(value):
        return pd.NA

    value = str(value).strip()

    # Keep unknown budgets as unknown
    if value.lower() in {
        "tbd",
        "depends",
        "unknown",
        "n/a",
        "na"
    }:
        return pd.NA

    return value


df["monthly_budget"] = (
    df["budget_estimate"]
    .apply(clean_budget)
)


## ============================================================
# 6. INTENT EXTRACTION
# ============================================================

def classify_intent(notes):

    if pd.isna(notes):
        return "low"

    text = str(notes).lower()

    # HIGH INTENT
    high_intent_patterns = [
        r"\basap\b",
        r"\bready to start\b",
        r"\bready to move\b",
        r"\bready to proceed\b",
        r"\bwants to start\b",
        r"\bwants to move\b",
        r"\bwant to proceed\b",
        r"\bready to pilot\b",
        r"\bstart immediately\b",
        r"\bstart this month\b",
        r"\bneed.*immediately\b",
        r"\bapproved\b",
        r"\bshortlist\b",
        r"\bcomparing vendors\b",
        r"\bactively looking\b",
        r"\bhave some budget\b",
        r"\bcomparing a few options\b",
        r"\bdecision in about a month\b",
    ]

    for pattern in high_intent_patterns:
        if re.search(pattern, text):
            return "high"

    # LOW INTENT
    low_intent_patterns = [
        r"\bjust researching\b",
        r"\bmostly researching\b",
        r"\bjust browsing\b",
        r"\bjust learning\b",
        r"\bmaybe later\b",
        r"\bnot looking to buy\b",
        r"\bnot ready\b",
        r"\bno plans\b",
        r"\bno immediate\b",
        r"\bnot totally sure what we need\b",
    ]

    for pattern in low_intent_patterns:
        if re.search(pattern, text):
            return "low"

    # Otherwise there is some evidence of interest
    medium_intent_patterns = [
        r"\binterested\b",
        r"\blooking for\b",
        r"\bconsidering\b",
        r"\bwould like\b",
        r"\bwanted to know\b",
        r"\bneed\b",
        r"\bwant\b",
        r"\bplanning\b",
        r"\bbudget not locked yet\b",
        r"\bprice sensitive\b",
    ]

    for pattern in medium_intent_patterns:
        if re.search(pattern, text):
            return "medium"

    # Conservative default
    return "low"


df["intent"] = (
    df["notes"]
    .apply(classify_intent)
)
# ============================================================
# 7. PAIN LEVEL EXTRACTION
# ============================================================

def classify_pain_level(notes):

    if pd.isna(notes):
        return "low"

    text = str(notes).lower()

    # HIGH PAIN
    high_pain_patterns = [
        r"\bmanual process\b",
        r"\bmanual\b",
        r"\btakes too much time\b",
        r"\btime[- ]consuming\b",
        r"\bslow\b",
        r"\bbottleneck\b",
        r"\bbacklog\b",
        r"\bfalling behind\b",
        r"\bcan't keep up\b",
        r"\bcannot keep up\b",
        r"\bscaling issue\b",
        r"\bscaling problem\b",
        r"\bproblem\b",
        r"\bmajor issue\b",
        r"\bhuge issue\b",
        r"\bfrustrat",
        r"\bstruggling\b",
        r"\btoo many\b",
        r"\boverwhelmed\b",
        r"\berrors\b",
        r"\bmistakes\b",
        r"\blost leads\b",
        r"\bleads are slipping\b",
        r"\bneed.*automated\b",
        r"\bwant.*automated\b",
        r"\bautomate.*end to end\b",
    ]

    for pattern in high_pain_patterns:
        if re.search(pattern, text):
            return "high"

    # MEDIUM PAIN
    medium_pain_patterns = [
        r"\bwould like to improve\b",
        r"\blooking to improve\b",
        r"\bneed help\b",
        r"\bneed support\b",
        r"\bwould like\b",
        r"\blooking for\b",
        r"\btrying to\b",
        r"\bwant to automate\b",
        r"\binterested in automation\b",
        r"\bimprove efficiency\b",
        r"\bsave time\b",
    ]

    for pattern in medium_pain_patterns:
        if re.search(pattern, text):
            return "medium"

    # Conservative default
    return "low"


df["pain_level"] = (
    df["notes"]
    .apply(classify_pain_level)
)


# ============================================================
# 8. RENAME COLUMNS FOR FINAL OUTPUT
# ============================================================

df = df.rename(
    columns={
        "company": "company_name",
        "monthly_budget": "budget"
    }
)


# ============================================================
# 9. FINAL COLUMN ORDER
# ============================================================

final_columns = [
    "lead_id",
    "name",
    "company_name",
    "email",
    "budget",
    "notes",
    "intent",
    "pain_level"
]

df = df[final_columns]


# ============================================================
# 10. SAVE
# ============================================================

df.to_csv(
    OUTPUT_FILE,
    index=False
)


# ============================================================
# 11. SUMMARY
# ============================================================

print("\n================================")
print("SIGNAL EXTRACTION COMPLETE")
print("================================")

print(f"Final leads: {len(df)}")

print("\nIntent distribution:")
print(df["intent"].value_counts())

print("\nPain level distribution:")
print(df["pain_level"].value_counts())

print(f"\nSaved to: {OUTPUT_FILE}")


# ============================================================
# 12. PREVIEW
# ============================================================

print("\nPreview:")
print(
    df.head(10).to_string(index=False)
)