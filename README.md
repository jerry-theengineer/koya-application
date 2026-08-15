# koya-application
lead sorting pipeline\
# Lead Triage System

An automated lead qualification system that processes messy lead exports, extracts buying signals from conversation notes, scores leads, and prioritizes them for sales follow-up.

## Problem

Marketing agencies may receive hundreds of leads with inconsistent data and free-text conversation notes. Manually reviewing every lead is time-consuming and makes prioritization difficult.

This system converts a lead export into a ranked list with three recommendations:

- CONTACT NOW
- NURTURE
- DISQUALIFY

## How It Works

The system follows this pipeline:

CSV Upload
↓
Data Cleaning & Normalization
↓
Duplicate Detection
↓
Signal Extraction from Notes
↓
Lead Scoring
↓
Qualification
↓
Ranked Results

### 1. Data Cleaning

The system:

- removes empty rows and repeated headers
- normalizes text fields
- handles missing values
- removes duplicate lead IDs while keeping the first occurrence
- preserves legitimate leads with incomplete information

### 2. Signal Extraction

The free-text `notes` field is analyzed to identify:

- Intent
- Pain level

The extraction uses rules developed from patterns observed in the provided dataset.

### 3. Scoring

Leads are scored using:

- Buying intent
- Business pain
- Available budget
- Contactability

Explicit disqualifying signals override the numerical score.

### 4. Qualification

Leads are assigned one of three recommendations:

| Recommendation | Meaning |
|---|---|
| CONTACT NOW | Strong opportunity with sufficient buying signals |
| NURTURE | Potential opportunity but not strong enough for immediate outreach |
| DISQUALIFY | Poor fit, non-buyer, spam, or otherwise unsuitable lead |

## Output

The system produces a ranked dataset containing:

- Lead ID
- Name
- Company
- Email
- Budget
- Notes
- Intent
- Pain Level
- Score
- Recommendation
- Reason

The results can be reviewed in the web application and downloaded for further use.

## Running Locally

Install the dependencies:

```bash
pip install -r requirements.txt
