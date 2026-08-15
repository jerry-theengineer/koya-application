import pandas as pd
import re
from pathlib import Path


# ============================================================
# CONFIG
# ============================================================

INPUT_FILE = Path("leads_with_signals.csv")
OUTPUT_FILE = Path("qualified_leads.csv")


# ============================================================
# 1. LOAD DATA
# ============================================================

df = pd.read_csv(INPUT_FILE)

print(f"Loaded {len(df)} leads")


# ============================================================
# 2. NORMALIZE VALUES
# ============================================================

df["intent"] = (
    df["intent"]
    .fillna("low")
    .astype(str)
    .str.lower()
    .str.strip()
)

df["pain_level"] = (
    df["pain_level"]
    .fillna("low")
    .astype(str)
    .str.lower()
    .str.strip()
)


# ============================================================
# 3. INTENT SCORE
# ============================================================

intent_scores = {
    "high": 35,
    "medium": 20,
    "low": 5
}

df["intent_score"] = (
    df["intent"]
    .map(intent_scores)
    .fillna(0)
)


# ============================================================
# 4. PAIN SCORE
# ============================================================

pain_scores = {
    "high": 25,
    "medium": 15,
    "low": 5
}

df["pain_score"] = (
    df["pain_level"]
    .map(pain_scores)
    .fillna(0)
)


# ============================================================
# 5. BUDGET SCORE
# ============================================================

def calculate_budget_score(value):

    if pd.isna(value):
        return 0

    try:
        budget = float(value)
    except (ValueError, TypeError):
        return 0

    if budget >= 5000:
        return 20

    if budget >= 1000:
        return 15

    if budget > 0:
        return 5

    return 0


df["budget_score"] = (
    df["budget"]
    .apply(calculate_budget_score)
)


# ============================================================
# 6. CONTACTABILITY SCORE
# ============================================================

def valid_email(value):

    if pd.isna(value):
        return False

    email = str(value).strip()

    pattern = r"^[^@\s]+@[^@\s]+\.[^@\s]+$"

    return bool(
        re.match(pattern, email)
    )


df["email_valid"] = (
    df["email"]
    .apply(valid_email)
)

df["contactability_score"] = (
    df["email_valid"]
    .astype(int) * 10
)


# ============================================================
# 7. BASE SCORE
# ============================================================

df["score"] = (
    df["intent_score"]
    + df["pain_score"]
    + df["budget_score"]
    + df["contactability_score"]
)


# ============================================================
# 8. DISQUALIFIER DETECTION
# ============================================================

def detect_disqualifier(notes):

    if pd.isna(notes):
        return None

    text = str(notes).lower()

    # Spam
    spam_patterns = [
        "you have won",
        "click here to claim",
        "cheap smm panel",
        "buy followers",
        "buy likes"
    ]

    for pattern in spam_patterns:
        if pattern in text:
            return "spam"

    # Job seekers
    job_patterns = [
        "looking for a role",
        "looking for a job",
        "are you hiring",
        "attaching my cv",
        "send my cv"
    ]

    for pattern in job_patterns:
        if pattern in text:
            return "job seeker"

    # Students / academic research
    student_patterns = [
        "cs student",
        "student",
        "final year",
        "university project",
        "academic project",
        "research project"
    ]

    for pattern in student_patterns:
        if pattern in text:
            return "student/research"

    # Explicit non-buyers
    non_buyer_patterns = [
        "not looking to buy",
        "not a direct buyer",
        "not a buyer",
        "just learning",
        "free template",
        "free resources"
    ]

    for pattern in non_buyer_patterns:
        if pattern in text:
            return "not a buyer"

    return None


df["disqualifier"] = (
    df["notes"]
    .apply(detect_disqualifier)
)


# ============================================================
# 9. RECOMMENDATION
# ============================================================

def determine_recommendation(row):

    # Disqualifiers override numerical score
    if pd.notna(row["disqualifier"]):
        return "DISQUALIFY"

    score = row["score"]

    if score >= 65:
        return "CONTACT NOW"

    if score >= 40:
        return "NURTURE"

    return "DISQUALIFY"


df["recommendation"] = (
    df.apply(
        determine_recommendation,
        axis=1
    )
)


# ============================================================
# 10. EXPLANATION
# ============================================================

def build_reason(row):

    reasons = []

    # Positive signals
    if row["intent"] == "high":
        reasons.append("high buying intent")
    elif row["intent"] == "medium":
        reasons.append("moderate buying intent")

    if row["pain_level"] == "high":
        reasons.append("significant business pain")
    elif row["pain_level"] == "medium":
        reasons.append("moderate business pain")

    if row["budget_score"] >= 20:
        reasons.append("strong stated budget")
    elif row["budget_score"] > 0:
        reasons.append("some budget indicated")

    if row["email_valid"]:
        reasons.append("contactable email")

    # Negative signals
    if row["disqualifier"]:
        return (
            f"Disqualified: "
            f"{row['disqualifier']}."
        )

    if not reasons:
        return "Limited qualification signals."

    return (
        "Qualified based on "
        + ", ".join(reasons)
        + "."
    )


df["reason"] = (
    df.apply(
        build_reason,
        axis=1
    )
)


# ============================================================
# 11. RANK LEADS
# ============================================================
recommendation_order = {
    "CONTACT NOW": 1,
    "NURTURE": 2,
    "DISQUALIFY": 3
}

df["recommendation_order"] = (
    df["recommendation"].map(recommendation_order)
)

df = df.sort_values(
    by=["recommendation_order", "score"],
    ascending=[True, False]
)


# ============================================================
# 12. SAVE
# ============================================================

df.to_csv(
    OUTPUT_FILE,
    index=False
)


# ============================================================
# 13. SUMMARY
# ============================================================

print("\n==============================")
print("SCORING COMPLETE")
print("==============================")

print("\nRecommendation distribution:")

print(
    df["recommendation"]
    .value_counts()
)

print("\nScore distribution:")

print(
    df["score"]
    .describe()
)

print(
    f"\nSaved to: {OUTPUT_FILE}"
)


