from __future__ import annotations

import io
import math
import random
from datetime import datetime, timedelta
from typing import BinaryIO

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st
from babel.core import get_global
from babel.numbers import format_currency, get_currency_name
from pandas.io.formats.style import Styler


st.set_page_config(
    page_title="Sentinel | Fraud Intelligence",
    page_icon="◈",
    layout="wide",
    initial_sidebar_state="expanded",
)

NAVY = "#101828"
MUTED = "#475467"
TEAL = "#12B8A6"
RED = "#E5484D"
AMBER = "#F5A524"
GREEN = "#12A878"

CATEGORIES = [
    "Shopping",
    "Travel",
    "Dining",
    "Digital goods",
    "Groceries",
    "Subscriptions",
    "Cash withdrawal",
]
MERCHANTS = [
    "Northstar Market",
    "Atlas Travel Co.",
    "Common Ground Cafe",
    "Pixel & Pine",
    "Harbor Grocery",
    "Cloudline Services",
    "Metro Cashpoint",
    "Juniper Outfitters",
    "Orbit Electronics",
    "Copper Kettle",
    "Bluebird Pharmacy",
    "Daylight Books",
]
CITIES = [
    "New York, US",
    "London, UK",
    "Toronto, CA",
    "Sydney, AU",
    "Singapore, SG",
    "Berlin, DE",
    "Chicago, US",
    "Amsterdam, NL",
]
CHANNELS = ["Card present", "Online", "Mobile wallet"]
CASE_DISPLAY_LIMIT = 500
FX_URL = "https://open.er-api.com/v6/latest/USD"


def get_active_currency_codes() -> list[str]:
    today = (datetime.now().year, datetime.now().month, datetime.now().day)
    codes = {"USD"}
    for entries in get_global("territory_currencies").values():
        for code, start, end, tender in entries:
            if tender and (start is None or start <= today) and (end is None or end >= today):
                codes.add(code)
    return sorted(codes)


CURRENCY_CODES = get_active_currency_codes()


def currency_label(code: str) -> str:
    name = get_currency_name(code, locale="en") or code
    return f"{code} — {name}"


def format_display_amount(usd_amount: float, currency: str, rates: dict[str, float]) -> str:
    rate = rates.get(currency)
    if rate is None:
        raise ValueError(f"No USD exchange rate is available for {currency}.")
    return format_currency(usd_amount * rate, currency, locale="en")


def format_source_amounts(transactions: pd.DataFrame) -> pd.Series:
    return pd.Series(
        [
            format_currency(amount, currency, locale="en")
            for amount, currency in zip(transactions["Amount"], transactions["Currency"])
        ],
        index=transactions.index,
        dtype="object",
    )


def format_currency_amounts(
    amount: float,
    source_currency: str,
    usd_amount: float,
    display_currency: str,
    rates: dict[str, float],
) -> tuple[str, str | None]:
    source_amount = f"{format_currency(amount, source_currency, locale='en')} ({source_currency})"
    if source_currency == display_currency:
        return source_amount, None
    display_amount = (
        f"{format_display_amount(usd_amount, display_currency, rates)} ({display_currency})"
    )
    return source_amount, display_amount


@st.cache_data(ttl=3600, show_spinner=False)
def get_exchange_rates() -> tuple[dict[str, float] | None, str | None, str | None]:
    try:
        response = requests.get(FX_URL, timeout=8)
        response.raise_for_status()
    except requests.exceptions.RequestException as error:
        return None, f"Live exchange rates are unavailable: {error}", None
    try:
        payload = response.json()
    except ValueError as error:
        return None, f"The exchange-rate service returned invalid JSON: {error}", None
    raw_rates = payload.get("rates")
    if payload.get("result") != "success" or not isinstance(raw_rates, dict):
        return None, "The exchange-rate service did not return usable rates.", None
    rates = {}
    for code, value in raw_rates.items():
        try:
            numeric_value = float(value)
        except (TypeError, ValueError):
            continue
        if code in CURRENCY_CODES and numeric_value > 0 and math.isfinite(numeric_value):
            rates[code] = numeric_value
    rates["USD"] = 1.0
    if len(rates) == 1:
        return None, "The exchange-rate service returned no supported currencies.", None
    return rates, None, payload.get("time_last_update_utc")
REVIEW_STATUSES = [
    "Open",
    "Investigating",
    "Confirmed fraud",
    "False positive",
    "Resolved",
]


def score_transaction(
    amount: float,
    account_age_days: int,
    txns_last_hour: int,
    distance_from_home_km: float,
    card_present: bool,
    hour: int,
    failed_attempts: int = 0,
    new_device: bool = False,
    average_amount: float = 0.0,
    merchant_risk: str = "Normal",
) -> tuple[int, list[str]]:
    """Return an explainable demo risk score and the rules that triggered it."""
    score = 8
    reasons = []
    if amount >= 3000:
        score += 30
        reasons.append("Very large transaction")
    elif amount >= 1200:
        score += 20
        reasons.append("Unusually large transaction")
    if txns_last_hour >= 6:
        score += 25
        reasons.append("High transaction velocity")
    elif txns_last_hour >= 4:
        score += 14
        reasons.append("Elevated transaction velocity")
    if distance_from_home_km >= 500:
        score += 24
        reasons.append("Transaction far from home")
    elif distance_from_home_km >= 200:
        score += 15
        reasons.append("Unusual transaction location")
    if account_age_days <= 7:
        score += 20
        reasons.append("New account")
    elif account_age_days <= 30:
        score += 10
        reasons.append("Recently opened account")
    if not card_present:
        score += 8
        reasons.append("Card not present")
    if hour < 5 or hour >= 23:
        score += 8
        reasons.append("Unusual transaction hour")
    if failed_attempts >= 5:
        score += 16
        reasons.append("Repeated failed attempts")
    elif failed_attempts >= 3:
        score += 9
        reasons.append("Multiple failed attempts")
    if new_device:
        score += 12
        reasons.append("New device")
    if average_amount > 0 and amount >= average_amount * 3 and amount >= 250:
        score += 12
        reasons.append("Amount is unusually high for this account")
    if merchant_risk.casefold() == "high":
        score += 10
        reasons.append("Elevated merchant risk")
    return min(score, 99), reasons


def apply_risk_bands(
    transactions: pd.DataFrame,
    monitor_threshold: int,
    review_threshold: int,
) -> pd.DataFrame:
    result = transactions.copy()
    result["Risk level"] = result["Risk score"].map(
        lambda score: "High" if score >= review_threshold
        else "Medium" if score >= monitor_threshold else "Low"
    )
    result["Decision"] = result["Risk level"].map(
        {"High": "Review", "Medium": "Monitor", "Low": "Approved"}
    )
    return result


def evaluate_labeled_transactions(
    transactions: pd.DataFrame,
    review_threshold: int,
) -> dict[str, int | float] | None:
    labeled = transactions[transactions["Actual fraud"].notna()]
    if labeled.empty:
        return None
    actual = labeled["Actual fraud"].astype(bool)
    predicted = labeled["Risk score"] >= review_threshold
    true_positive = int((actual & predicted).sum())
    false_positive = int((~actual & predicted).sum())
    false_negative = int((actual & ~predicted).sum())
    true_negative = int((~actual & ~predicted).sum())
    precision = true_positive / max(true_positive + false_positive, 1)
    recall = true_positive / max(true_positive + false_negative, 1)
    return {
        "true_positive": true_positive,
        "false_positive": false_positive,
        "false_negative": false_negative,
        "true_negative": true_negative,
        "precision": precision,
        "recall": recall,
        "f1": 2 * precision * recall / max(precision + recall, 1e-12),
    }


def _parse_boolean(value: object) -> bool | None:
    if pd.isna(value):
        return None
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)) and value in (0, 1):
        return bool(value)
    normalized = str(value).strip().casefold()
    if normalized in {"true", "1", "yes", "y", "fraud", "present"}:
        return True
    if normalized in {"false", "0", "no", "n", "legitimate", "absent"}:
        return False
    return None


def normalize_uploaded_csv(
    file_source: bytes | BinaryIO,
    fx_rates: dict[str, float],
) -> tuple[pd.DataFrame | None, str | None]:
    """Validate a CSV and convert supported aliases to the dashboard schema."""
    try:
        source = io.BytesIO(file_source) if isinstance(file_source, bytes) else file_source
        source.seek(0)
        raw = pd.read_csv(source)
    except (pd.errors.ParserError, UnicodeDecodeError, ValueError) as error:
        return None, f"Could not read this CSV: {error}"
    if raw.empty:
        return None, "The CSV has headers but contains no transaction rows."
    if len(raw) > 50000:
        return None, "For this demo, CSV uploads are limited to 50,000 rows."

    canonical = {
        "Transaction ID": ["transaction_id", "id", "reference"],
        "Time": ["time", "timestamp", "transaction_time", "datetime", "date"],
        "Amount": ["amount", "transaction_amount"],
        "Currency": ["currency", "currency_code", "ccy"],
        "Merchant": ["merchant", "merchant_name"],
        "Category": ["category", "merchant_category", "type"],
        "Location": ["location", "city", "country"],
        "Channel": ["channel", "payment_channel", "entry_mode"],
        "Account age (days)": ["account_age_days", "account_age"],
        "Transactions last hour": ["txns_last_hour", "transactions_last_hour", "velocity"],
        "Distance from home (km)": ["distance_from_home_km", "distance_km", "distance_from_home"],
        "Card present": ["card_present", "is_card_present"],
        "Failed attempts (24h)": ["failed_attempts", "failed_attempts_24h"],
        "New device": ["is_new_device", "new_device", "device_new"],
        "Average amount": ["avg_transaction_amount", "average_amount", "avg_amount", "baseline_amount"],
        "Merchant risk": ["merchant_risk"],
        "Actual fraud": ["actual_fraud", "is_fraud", "fraud"],
    }
    original_by_key = {
        str(column).strip().casefold().replace(" ", "_"): column
        for column in raw.columns
    }
    rename = {}
    for target, aliases in canonical.items():
        for alias in aliases:
            original = original_by_key.get(alias)
            if original is not None:
                rename[original] = target
                break
    transactions = raw.rename(columns=rename).copy()
    if transactions.columns.duplicated().any():
        return None, "The CSV has multiple columns that map to the same field."
    if "Amount" not in transactions:
        return None, "The CSV must include an Amount column."

    row_count = len(transactions)
    default_values = {
        "Transaction ID": [f"UPLOAD-{index + 1:05d}" for index in range(row_count)],
        "Merchant": ["Uploaded merchant"] * row_count,
        "Currency": ["USD"] * row_count,
        "Category": ["Other"] * row_count,
        "Location": ["Unknown"] * row_count,
        "Channel": ["Online"] * row_count,
        "Account age (days)": [365] * row_count,
        "Transactions last hour": [1] * row_count,
        "Distance from home (km)": [0] * row_count,
        "Failed attempts (24h)": [0] * row_count,
        "New device": [False] * row_count,
        "Average amount": [0] * row_count,
        "Merchant risk": ["Normal"] * row_count,
    }
    for column, defaults in default_values.items():
        if column not in transactions:
            transactions[column] = defaults
        else:
            transactions[column] = transactions[column].where(
                transactions[column].notna(), pd.Series(defaults, index=transactions.index)
            )

    numeric_defaults = {
        "Amount": None,
        "Account age (days)": 365,
        "Transactions last hour": 1,
        "Distance from home (km)": 0,
        "Failed attempts (24h)": 0,
        "Average amount": 0,
    }
    for column, default in numeric_defaults.items():
        values = pd.to_numeric(transactions[column], errors="coerce")
        if column == "Amount" and values.isna().any():
            return None, "Amount contains missing or non-numeric values."
        invalid = transactions[column].notna() & values.isna()
        if invalid.any():
            return None, f"{column} contains non-numeric values."
        if not values.map(math.isfinite).all():
            return None, f"{column} must contain finite values."
        if column in {"Account age (days)", "Transactions last hour", "Failed attempts (24h)"}:
            if not values.mod(1).eq(0).all():
                return None, f"{column} must contain whole numbers."
        transactions[column] = values if default is None else values.fillna(default)
        if (transactions[column] < 0).any():
            return None, f"{column} cannot contain negative values."

    transactions["Currency"] = transactions["Currency"].astype(str).str.strip().str.upper()
    invalid_currencies = sorted(set(transactions["Currency"]) - set(CURRENCY_CODES))
    if invalid_currencies:
        return None, f"Unsupported currency code(s): {', '.join(invalid_currencies[:8])}."
    missing_rates = sorted(set(transactions["Currency"]) - set(fx_rates))
    if missing_rates:
        return None, f"No live exchange rate is available for: {', '.join(missing_rates)}."
    transactions["USD amount"] = transactions.apply(
        lambda row: float(row["Amount"]) / fx_rates[row["Currency"]],
        axis=1,
    )
    transactions["Average amount"] = transactions.apply(
        lambda row: float(row["Average amount"]) / fx_rates[row["Currency"]],
        axis=1,
    )

    if "Time" in transactions:
        timestamps = pd.to_datetime(transactions["Time"], errors="coerce", utc=True)
        if timestamps.isna().any():
            return None, "Time contains dates that could not be understood."
        transactions["Time"] = timestamps.dt.tz_localize(None)
    else:
        now = datetime.now()
        transactions["Time"] = [
            now - timedelta(minutes=index) for index in range(row_count)
        ]

    if transactions["Transaction ID"].astype(str).duplicated().any():
        return None, "Transaction IDs must be unique. Remove duplicate IDs and retry."

    if "Card present" in raw.rename(columns=rename):
        card_present = transactions["Card present"].map(_parse_boolean)
        if card_present.isna().any():
            return None, "Card present must contain true/false, yes/no, or 1/0 values."
        transactions["Card present"] = card_present.astype(bool)
    else:
        transactions["Card present"] = transactions["Channel"].astype(str).str.casefold().eq("card present")

    for column, default in [("New device", False), ("Actual fraud", pd.NA)]:
        if column not in transactions:
            transactions[column] = default
        parsed = transactions[column].map(_parse_boolean)
        if column == "New device" and parsed.isna().any():
            return None, "New device must contain true/false, yes/no, or 1/0 values."
        if column == "Actual fraud":
            invalid_labels = transactions[column].notna() & parsed.isna()
            if invalid_labels.any():
                return None, "Actual fraud labels must contain true/false, yes/no, or 1/0 values."
            transactions[column] = pd.Series(parsed, dtype="boolean")
        else:
            transactions[column] = parsed.fillna(False).astype(bool)

    transactions["Merchant risk"] = (
        transactions["Merchant risk"].astype(str).str.strip().str.title()
    )
    transactions.loc[
        ~transactions["Merchant risk"].isin(["Low", "Normal", "High"]), "Merchant risk"
    ] = "Normal"
    transactions["Risk score"] = transactions.apply(
        lambda row: score_transaction(
            amount=float(row["USD amount"]),
            account_age_days=int(row["Account age (days)"]),
            txns_last_hour=int(row["Transactions last hour"]),
            distance_from_home_km=float(row["Distance from home (km)"]),
            card_present=bool(row["Card present"]),
            hour=int(row["Time"].hour),
            failed_attempts=int(row["Failed attempts (24h)"]),
            new_device=bool(row["New device"]),
            average_amount=float(row["Average amount"]),
            merchant_risk=str(row["Merchant risk"]),
        ),
        axis=1,
    )
    transactions["Reasons"] = transactions["Risk score"].map(
        lambda result: ", ".join(result[1]) if result[1] else "No unusual signals"
    )
    transactions["Risk score"] = transactions["Risk score"].map(lambda result: result[0])
    return transactions.sort_values("Time", ascending=False).reset_index(drop=True), None


def make_demo_data(count: int = 720) -> pd.DataFrame:
    """Create reproducible, fictional transactions for exploring the interface."""
    rng = random.Random(2026)
    now = datetime.now().replace(minute=0, second=0, microsecond=0)
    rows = []
    for index in range(count):
        is_fraud = rng.random() < 0.045
        high_risk_pattern = is_fraud and rng.random() < 0.78
        if high_risk_pattern:
            amount = round(rng.uniform(1250, 6200), 2)
            account_age = rng.randint(1, 21)
            velocity = rng.randint(4, 10)
            distance = rng.uniform(220, 2400)
            card_present = rng.random() < 0.2
            hour = rng.choice([1, 2, 3, 4, 23])
            city = rng.choice(CITIES[1:])
            failed_attempts = rng.randint(2, 8)
            new_device = rng.random() < 0.75
            average_amount = round(rng.uniform(40, 350), 2)
            merchant_risk = rng.choice(["Normal", "High"])
        elif is_fraud:
            amount = round(min(rng.lognormvariate(5.1, 1.05), 2400), 2)
            account_age = rng.randint(8, 1500)
            velocity = rng.randint(1, 5)
            distance = rng.uniform(0, 600)
            card_present = rng.random() < 0.55
            hour = rng.randint(5, 23)
            city = rng.choice(CITIES)
            failed_attempts = rng.randint(0, 4)
            new_device = rng.random() < 0.18
            average_amount = round(rng.uniform(35, 400), 2)
            merchant_risk = rng.choices(["Low", "Normal", "High"], weights=[25, 60, 15])[0]
        else:
            amount = round(min(rng.lognormvariate(3.55, 0.95), 1180), 2)
            if rng.random() < 0.015:
                amount = round(rng.uniform(1250, 2200), 2)
            account_age = rng.randint(31, 2500)
            velocity = rng.randint(1, 4)
            if rng.random() < 0.02:
                velocity = rng.randint(5, 7)
            distance = rng.uniform(0, 160)
            if rng.random() < 0.02:
                distance = rng.uniform(200, 700)
            card_present = rng.random() < 0.62
            hour = rng.randint(6, 22)
            city = rng.choice(CITIES)
            failed_attempts = rng.choices([0, 1, 2, 3], weights=[70, 20, 8, 2])[0]
            new_device = rng.random() < 0.04
            average_amount = round(rng.uniform(30, 240), 2)
            merchant_risk = rng.choices(["Low", "Normal", "High"], weights=[35, 60, 5])[0]
        day = (now - timedelta(days=rng.randint(0, 13))).date()
        timestamp = datetime.combine(day, datetime.min.time()).replace(
            hour=hour, minute=rng.randint(0, 59)
        )
        risk, reasons = score_transaction(
            amount, account_age, velocity, distance, card_present, hour,
            failed_attempts, new_device, average_amount, merchant_risk,
        )
        rows.append(
            {
                "Transaction ID": f"TXN-{now.strftime('%y%m%d')}-{index + 1:04d}",
                "Time": timestamp,
                "Amount": amount,
                "Currency": "USD",
                "USD amount": amount,
                "Merchant": rng.choice(MERCHANTS),
                "Category": rng.choice(CATEGORIES),
                "Location": city,
                "Channel": "Card present" if card_present else rng.choice(CHANNELS[1:]),
                "Account age (days)": account_age,
                "Transactions last hour": velocity,
                "Distance from home (km)": round(distance, 1),
                "Card present": card_present,
                "Failed attempts (24h)": failed_attempts,
                "New device": new_device,
                "Average amount": average_amount,
                "Merchant risk": merchant_risk,
                "Risk score": risk,
                "Risk level": "High" if risk >= 65 else "Medium" if risk >= 35 else "Low",
                "Decision": "Review" if risk >= 65 else "Monitor" if risk >= 35 else "Approved",
                "Actual fraud": is_fraud,
                "Reasons": ", ".join(reasons) if reasons else "No unusual signals",
            }
        )
    return pd.DataFrame(rows).sort_values("Time", ascending=False).reset_index(drop=True)


@st.cache_data(show_spinner=False)
def get_demo_data() -> pd.DataFrame:
    return make_demo_data()


st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@400;500;600;700;800&display=swap');
    :root { --ink:#101828; --muted:#475467; --line:#EAECF0; --teal:#12B8A6; }
    html, body, [class*="css"] { font-family:'DM Sans',sans-serif; }
    .stApp { background:#F7F9FC; color:var(--ink); }
    [data-testid="stHeader"] { background:#F7F9FC; }
    [data-testid="stSidebar"] { background:#111827; border-right:0; width:300px !important; min-width:300px !important; }
    @media (max-width:640px) {
        [data-testid="stSidebar"] { width:85vw !important; min-width:85vw !important; }
    }
    [data-testid="stSidebar"] * { color:#E5E7EB; }
    [data-testid="stSidebar"] [data-testid="stRadio"] label { padding:5px 0; }
    [data-testid="stSidebar"] hr { border-color:#293244; }
    [data-testid="stSidebar"] .stCaption { color:#98A2B3 !important; }
    [data-testid="stSidebar"] [data-testid="stSelectbox"] label,
    [data-testid="stSidebar"] [data-testid="stSlider"] label { color:#D0D5DD; }
    .block-container { max-width:1440px; padding-top:2rem; padding-bottom:3rem; }
    [data-testid="stMain"] [data-testid="stWidgetLabel"],
    [data-testid="stMain"] [data-testid="stWidgetLabel"] * { color:#344054 !important; }
    [data-testid="stMain"] button[data-testid="stBaseButton-secondary"] {
        color:#344054 !important; background:#FFFFFF !important; border:1px solid #D0D5DD !important;
    }
    [data-testid="stMain"] button[data-testid="stBaseButton-secondary"] * { color:inherit !important; }
    [data-testid="stMain"] [data-testid="stFileUploaderDropzone"] {
        background:#FFFFFF !important; border-color:#D0D5DD !important;
    }
    [data-testid="stMain"] [data-testid="stFileUploaderDropzoneInstructions"] { color:var(--muted) !important; }
    h1,h2,h3 { font-family:'Manrope',sans-serif !important; letter-spacing:-.04em; color:#101828; }
    h1 { font-weight:800 !important; }
    .eyebrow { color:#08766E; text-transform:uppercase; font-weight:700; font-size:.73rem; letter-spacing:.13em; }
    .hero { background:linear-gradient(120deg,#13243A 0%,#183750 62%,#136D73 100%);
        border-radius:20px; padding:28px 32px; color:white; margin:4px 0 24px; }
    .hero h2 { color:white; font-size:1.55rem; margin:.3rem 0 .45rem; }
    .hero p { color:#C9D8E5; margin:0; max-width:650px; line-height:1.6; }
    .hero-kicker { color:#71DED0; font-size:.72rem; text-transform:uppercase; letter-spacing:.14em; font-weight:700; }
    [data-testid="stMetric"] { background:white; border:1px solid #EAECF0; padding:18px 20px;
        border-radius:14px; box-shadow:0 2px 6px rgba(16,24,40,.025); }
    [data-testid="stMetricLabel"] p { color:var(--muted); font-size:.84rem; font-weight:500; }
    [data-testid="stMetricValue"] { color:#101828; font-family:'Manrope',sans-serif; font-weight:700; }
    [data-testid="stMetricDelta"] { font-size:.77rem; }
    [data-testid="stVerticalBlockBorderWrapper"] { background:white; border:1px solid #EAECF0; border-radius:15px; }
    .section-title { font-family:'Manrope',sans-serif; font-size:1.08rem; font-weight:700; letter-spacing:-.025em; }
    .section-note { color:var(--muted); font-size:.84rem; margin-top:-8px; }
    .pill { display:inline-block; padding:4px 10px; border-radius:99px; font-size:.76rem; font-weight:700; }
    .stButton > button { border-radius:10px; font-weight:600; }
    .stDownloadButton > button { border-radius:10px; font-weight:600; }
    [data-testid="stElementToolbar"] button[data-testid="stBaseButton-elementToolbar"],
    [data-testid="stElementToolbar"] button[data-testid="stBaseButton-elementToolbar"] svg {
        color:#F9FAFB !important;
        fill:#F9FAFB !important;
    }
    [data-testid="stDataFrameColumnVisibilityMenu"],
    [data-testid="stDataFrameColumnVisibilityMenu"] * {
        color:#F9FAFB !important;
    }
    [data-testid="stDataFrameColumnVisibilityMenu"] input + span {
        border:1px solid #667085 !important;
    }
    [data-testid="stDataFrameColumnVisibilityMenu"] input:checked + span,
    [data-testid="stDataFrameColumnVisibilityMenu"] input:indeterminate + span {
        border-color:#0B857F !important;
    }
    [data-testid="stSelectboxVirtualDropdown"],
    [data-testid="stSelectboxVirtualDropdown"] * {
        color:#F9FAFB !important;
    }
    [data-testid="stSelectboxVirtualDropdown"] [role="option"]:hover,
    [data-testid="stSelectboxVirtualDropdown"] [role="option"][aria-selected="true"] {
        background:#374151 !important;
    }
    div[data-testid="stForm"] { border:0; padding:0; }
    footer { visibility:hidden; }
    </style>
    """,
    unsafe_allow_html=True,
)


def section_heading(title: str, subtitle: str = "") -> None:
    st.markdown(f'<div class="section-title">{title}</div>', unsafe_allow_html=True)
    if subtitle:
        st.markdown(f'<div class="section-note">{subtitle}</div>', unsafe_allow_html=True)


def dark_table(frame: pd.DataFrame) -> Styler:
    heading_props = [
        ("background-color", "#0B1220"),
        ("color", "#F9FAFB"),
        ("border-color", "#374151"),
    ]
    return frame.style.set_properties(**{"color": "#F9FAFB"}).set_table_styles(
        [
            {"selector": selector, "props": heading_props}
            for selector in (".col_heading", ".row_heading", ".index_name")
        ]
    )


def score_color(score: int, monitor_threshold: int, review_threshold: int) -> str:
    return "#B42318" if score >= review_threshold else "#B54708" if score >= monitor_threshold else "#067647"


if st.session_state.get("nav_override"):
    st.session_state["page"] = st.session_state.pop("nav_override")

fx_rates, fx_error, fx_updated = get_exchange_rates()
fx_rates = dict(fx_rates or {"USD": 1.0})
live_currency_codes = set(fx_rates)
manual_fx_rates = st.session_state.setdefault("manual_fx_rates", {})
for code, rate in manual_fx_rates.items():
    if code in CURRENCY_CODES and code not in live_currency_codes and rate > 0 and math.isfinite(rate):
        fx_rates[code] = rate
currency_options = [code for code in CURRENCY_CODES if code in fx_rates]
missing_currency_codes = [code for code in CURRENCY_CODES if code not in fx_rates]
manual_currency_options = sorted(set(missing_currency_codes) | set(manual_fx_rates))

with st.sidebar:
    st.markdown(
        """
        <div style="padding:12px 0 22px;display:flex;align-items:center;gap:12px">
          <div style="width:42px;height:42px;border-radius:13px;background:#0B857F;
            display:grid;place-items:center;color:white;font-size:23px;font-weight:700">◈</div>
          <div><div style="font:800 19px Manrope,sans-serif;color:white">SENTINEL</div>
            <div style="font-size:11px;color:#98A2B3;letter-spacing:1px">FRAUD INTELLIGENCE</div></div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown('<div class="eyebrow" style="color:#67D8CA">WORKSPACE</div>', unsafe_allow_html=True)
    page = st.radio(
        "Workspace",
        ["Overview", "Transaction explorer", "Case management", "Risk assessment", "Data & controls"],
        label_visibility="collapsed",
        key="page",
    )
    st.markdown("---")
    st.markdown('<div class="eyebrow" style="color:#67D8CA">RISK POLICY</div>', unsafe_allow_html=True)
    review_threshold = st.slider(
        "Review at score", min_value=25, max_value=95, value=65,
        help="Scores at or above this value enter the review queue.",
    )
    monitor_threshold = st.slider(
        "Monitor at score", min_value=1, max_value=review_threshold - 1,
        value=min(35, review_threshold - 1),
        help="Scores at or above this value are monitored.",
    )
    lookback = st.selectbox(
        "Activity window", ["24 hours", "7 days", "14 days", "All data"], index=3
    )
    display_currency = st.selectbox(
        "Display currency",
        currency_options,
        index=currency_options.index("USD"),
        format_func=currency_label,
    )
    if fx_error:
        st.warning(f"{fx_error} Showing amounts in USD until rates are available.")
    elif fx_updated:
        st.caption(f"FX rates updated: {fx_updated}")
    st.caption(f"Live/manual rates available for {len(currency_options)} of {len(CURRENCY_CODES)} active currencies.")
    if manual_currency_options:
        with st.expander("Add a manual FX rate"):
            manual_currency = st.selectbox(
                "Currency for manual FX rate",
                manual_currency_options,
                format_func=currency_label,
            )
            manual_rate = st.number_input(
                f"Units of {manual_currency} per 1 USD",
                min_value=0.0,
                max_value=1_000_000_000.0,
                value=float(manual_fx_rates.get(manual_currency, 0.0)),
                step=0.01,
                format="%.6f",
                help="Enter a trusted rate. The app will not guess missing exchange rates.",
            )
            if st.button("Save or update manual FX rate", width="stretch"):
                if manual_rate <= 0:
                    st.error("Enter a positive exchange rate.")
                else:
                    manual_fx_rates[manual_currency] = float(manual_rate)
                    st.rerun()
    uploaded_data = st.session_state.get("uploaded_data")
    source_options = ["Synthetic demo data"]
    if uploaded_data is not None:
        source_options.append("Uploaded CSV")
    data_source = st.radio("Transaction data", source_options, label_visibility="collapsed")
    st.markdown("---")
    st.caption("LIVE MONITORING · DEMO ENVIRONMENT")
    st.markdown(
        f'<div style="font-size:12px;color:#98A2B3;padding-top:6px">'
        f'●&nbsp; Rules engine operational<br><br>Updated {datetime.now().strftime("%b %d, %Y · %H:%M")}'
        f"</div>",
        unsafe_allow_html=True,
    )
    st.markdown("---")
    st.caption("Demo data is fictional. Risk scores are illustrative, not production predictions.")

if data_source == "Uploaded CSV":
    data = st.session_state["uploaded_data"].copy()
else:
    data = get_demo_data()
if lookback != "All data":
    days = {"24 hours": 1, "7 days": 7, "14 days": 14}[lookback]
    cutoff = datetime.now() - timedelta(days=days)
    data = data[data["Time"] >= cutoff].copy()
data = apply_risk_bands(data, monitor_threshold, review_threshold)
case_reviews = st.session_state.setdefault("case_reviews", {})
dataset_namespace = (
    "synthetic"
    if data_source == "Synthetic demo data"
    else f"uploaded:{st.session_state.get('uploaded_filename', 'transactions.csv')}"
)


def case_review_key(transaction_id: str) -> str:
    return f"{dataset_namespace}:{transaction_id}"

if page == "Overview":
    st.markdown('<div class="eyebrow">RISK OPERATIONS &nbsp; / &nbsp; OVERVIEW</div>', unsafe_allow_html=True)
    st.title("Fraud intelligence")
    st.markdown(
        f"""
        <div class="hero">
          <div class="hero-kicker">◈ &nbsp; SENTINEL MONITORING</div>
          <h2>Every signal. One clear picture.</h2>
          <p>Monitor transaction patterns, prioritize suspicious activity, and understand the signals behind every review.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    high_risk = data[data["Risk score"] >= review_threshold].sort_values(
        ["Risk score", "Time"], ascending=[False, False]
    )
    evaluation = evaluate_labeled_transactions(data, review_threshold)
    labeled = data[data["Actual fraud"].notna()]
    labeled_fraud_value = labeled.loc[labeled["Actual fraud"].astype(bool), "USD amount"].sum()
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Monitored", f"{len(data):,}", lookback)
    m2.metric(
        "For review",
        f"{len(high_risk):,}",
        f"{len(high_risk) / max(len(data), 1):.1%} of volume",
    )
    m3.metric(
        "Precision",
        f"{evaluation['precision']:.1%}" if evaluation else "—",
        f"{len(labeled):,} labelled rows",
    )
    m4.metric(
        "Recall",
        f"{evaluation['recall']:.1%}" if evaluation else "—",
        f"{format_display_amount(labeled_fraud_value, display_currency, fx_rates)} labelled fraud"
        if evaluation else "Add fraud labels to evaluate",
    )
    st.write("")

    left, right = st.columns([1.55, 1], gap="large")
    with left:
        with st.container(border=True):
            section_heading("Transaction activity", "Daily transaction volume and high-risk alerts")
            daily = data.assign(Date=data["Time"].dt.date).groupby("Date").agg(
                Transactions=("Transaction ID", "count"),
                Alerts=("Risk score", lambda scores: int((scores >= review_threshold).sum())),
            ).reset_index()
            fig = go.Figure()
            fig.add_trace(go.Bar(
                x=daily["Date"], y=daily["Transactions"], name="Transactions",
                marker_color="#DCE8EF", hovertemplate="%{x|%b %d}<br>%{y} transactions<extra></extra>",
            ))
            fig.add_trace(go.Scatter(
                x=daily["Date"], y=daily["Alerts"], name="High-risk alerts",
                mode="lines+markers", line=dict(color=TEAL, width=3),
                marker=dict(size=6, color=TEAL), yaxis="y2",
                hovertemplate="%{x|%b %d}<br>%{y} alerts<extra></extra>",
            ))
            fig.update_layout(
                height=285, margin=dict(l=0, r=0, t=15, b=0), paper_bgcolor="white",
                plot_bgcolor="white", font=dict(family="DM Sans", color=MUTED, size=11),
                legend=dict(orientation="h", y=1.12, x=0),
                xaxis=dict(showgrid=False, title=None, tickformat="%b %d"),
                yaxis=dict(showgrid=True, gridcolor="#F0F2F5", title=None),
                yaxis2=dict(overlaying="y", side="right", showgrid=False, title=None),
                hovermode="x unified",
            )
            st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
    with right:
        with st.container(border=True):
            section_heading("Risk distribution", "Transactions by current risk tier")
            risk_counts = data["Risk level"].value_counts().reindex(["Low", "Medium", "High"], fill_value=0)
            fig = px.pie(
                names=risk_counts.index, values=risk_counts.values, hole=.72,
                color=risk_counts.index,
                color_discrete_map={"Low": GREEN, "Medium": AMBER, "High": RED},
            )
            fig.update_traces(
                textinfo="percent", textfont_size=12, marker=dict(line=dict(color="white", width=4)),
                hovertemplate="%{label}: %{value} (%{percent})<extra></extra>",
            )
            fig.update_layout(
                height=235, margin=dict(l=0, r=0, t=10, b=5), paper_bgcolor="white",
                showlegend=True, legend=dict(orientation="h", x=.05, y=-.08),
                font=dict(family="DM Sans", color=MUTED, size=11),
                annotations=[dict(text=f"<b>{len(data):,}</b><br><span style='font-size:11px'>total</span>",
                                  x=.5, y=.5, showarrow=False, font=dict(size=22, color=NAVY))],
            )
            st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
    st.write("")
    with st.container(border=True):
        head, button = st.columns([3, 1])
        with head:
            section_heading("Priority review queue", "Highest risk transactions requiring attention")
        with button:
            st.markdown("<div style='height:12px'></div>", unsafe_allow_html=True)
            if st.button("Open explorer →", width="stretch"):
                st.session_state["nav_override"] = "Transaction explorer"
                st.rerun()
        queue = high_risk.head(6)[
            [
                "Transaction ID", "Time", "Merchant", "Location", "Amount",
                "Currency", "USD amount", "Risk score", "Decision",
            ]
        ].copy()
        if queue.empty:
            st.info("No transactions currently meet the review threshold.")
        else:
            queue["Time"] = queue["Time"].dt.strftime("%b %d · %H:%M")
            queue["Source amount"] = format_source_amounts(queue)
            queue[f"Amount ({display_currency})"] = queue["USD amount"].map(
                lambda value: format_display_amount(value, display_currency, fx_rates)
            )
            queue.drop(columns=["Amount", "Currency", "USD amount"], inplace=True)
            st.dataframe(dark_table(queue), hide_index=True, width="stretch", height=270)
    with st.expander("Signal analysis & label-based evaluation"):
        analysis_col, evaluation_col = st.columns(2, gap="large")
        with analysis_col:
            section_heading("Most common risk signals")
            signals = (
                data.loc[data["Risk score"] >= monitor_threshold, "Reasons"]
                .str.split(", ")
                .explode()
            )
            signals = signals[signals != "No unusual signals"].value_counts().head(8)
            if signals.empty:
                st.info("No monitored risk signals in this activity window.")
            else:
                signal_fig = px.bar(
                    x=signals.values,
                    y=signals.index,
                    orientation="h",
                    labels={"x": "Transactions", "y": ""},
                    color_discrete_sequence=[TEAL],
                )
                signal_fig.update_layout(
                    height=290, margin=dict(l=0, r=0, t=10, b=0),
                    paper_bgcolor="white", plot_bgcolor="white",
                    font=dict(family="DM Sans", color=MUTED, size=11),
                    yaxis=dict(autorange="reversed"),
                )
                st.plotly_chart(signal_fig, width="stretch", config={"displayModeBar": False})
        with evaluation_col:
            section_heading("Label-based evaluation", "Illustrative only; computed on rows with known labels.")
            if evaluation:
                st.dataframe(
                    dark_table(pd.DataFrame(
                        {
                            "Predicted review": [evaluation["true_positive"], evaluation["false_positive"]],
                            "Predicted clear": [evaluation["false_negative"], evaluation["true_negative"]],
                        },
                        index=["Actual fraud", "Actual legitimate"],
                    )),
                    width="stretch",
                )
                st.caption(
                    f"F1 score: {evaluation['f1']:.1%}. Metrics use the configured "
                    f"review threshold ({review_threshold}) and are not evidence of production performance."
                )
            else:
                st.info("No transaction labels are available for this dataset.")

elif page == "Transaction explorer":
    st.markdown('<div class="eyebrow">RISK OPERATIONS &nbsp; / &nbsp; TRANSACTIONS</div>', unsafe_allow_html=True)
    st.title("Transaction explorer")
    st.markdown(
        f"Search, filter, and export activity from the **{data_source.lower()}** dataset "
        f"for the selected **{lookback.lower()}** window."
    )
    f1, f2, f3, f4 = st.columns([1.2, 1, 1, 1.2])
    with f1:
        query = st.text_input("Search", placeholder="Merchant, ID, or location")
    with f2:
        risk_filter = st.selectbox("Risk tier", ["All tiers", "High", "Medium", "Low"])
    with f3:
        category_filter = st.selectbox("Category", ["All categories"] + CATEGORIES)
    with f4:
        decision_filter = st.selectbox("Decision", ["All decisions", "Review", "Monitor", "Approved"])

    filtered = data.copy()
    if query:
        match = filtered[["Transaction ID", "Merchant", "Location", "Category", "Channel"]].astype(str).apply(
            lambda column: column.str.contains(query, case=False, na=False, regex=False)
        ).any(axis=1)
        filtered = filtered[match]
    if risk_filter != "All tiers":
        filtered = filtered[filtered["Risk level"] == risk_filter]
    if category_filter != "All categories":
        filtered = filtered[filtered["Category"] == category_filter]
    if decision_filter != "All decisions":
        filtered = filtered[filtered["Decision"] == decision_filter]

    st.write("")
    total, reviewed, download = st.columns([1, 1, 1])
    total.metric("Matching transactions", f"{len(filtered):,}")
    reviewed.metric(
        "High-risk in results",
        f"{int((filtered['Risk score'] >= review_threshold).sum()):,}",
    )
    with download:
        st.markdown("<div style='height:10px'></div>", unsafe_allow_html=True)
        export = filtered.drop(columns=["Actual fraud"], errors="ignore").to_csv(index=False).encode("utf-8")
        st.download_button(
            "↓  Export results (CSV)", data=export, file_name="sentinel_transactions.csv",
            mime="text/csv", width="stretch",
        )
    with st.container(border=True):
        section_heading("Transaction ledger", "Select a transaction below to inspect its signals and case status.")
        if filtered.empty:
            st.info("No transactions match these filters. Try broadening your search.")
        else:
            display = filtered.drop(
                columns=["Actual fraud", "Reasons", "USD amount", "Average amount"],
                errors="ignore",
            ).copy()
            display["Time"] = display["Time"].dt.strftime("%b %d, %Y · %H:%M")
            display["Source amount"] = format_source_amounts(display)
            display[f"Amount ({display_currency})"] = filtered["USD amount"].map(
                lambda value: format_display_amount(value, display_currency, fx_rates)
            )
            display.drop(columns=["Amount"], inplace=True)
            display["Case status"] = [
                case_reviews.get(case_review_key(transaction_id), {}).get(
                    "status", "Open" if risk_score >= review_threshold else "Not opened"
                )
                for transaction_id, risk_score in zip(
                    display["Transaction ID"], display["Risk score"]
                )
            ]
            st.dataframe(
                dark_table(display), width="stretch", hide_index=True, height=500,
                column_config={
                    "Risk score": st.column_config.ProgressColumn(
                        "Risk score", min_value=0, max_value=100, format="%d"
                    ),
                    "Decision": st.column_config.TextColumn("Decision"),
                },
            )
    if not filtered.empty:
        selected_id = st.selectbox("Inspect transaction", filtered["Transaction ID"].tolist())
        selected = filtered.loc[filtered["Transaction ID"] == selected_id].iloc[0]
        source_amount, display_amount = format_currency_amounts(
            selected["Amount"],
            selected["Currency"],
            selected["USD amount"],
            display_currency,
            fx_rates,
        )
        amount_details = f"**{source_amount}**"
        if display_amount is not None:
            amount_details += f" · {display_amount}"
        with st.container(border=True):
            section_heading(f"{selected['Transaction ID']} · Risk signals")
            st.write(
                f"**{selected['Merchant']}** · {selected['Location']} · "
                f"{amount_details} · {selected['Time'].strftime('%b %d, %Y at %H:%M')}"
            )
            st.progress(int(selected["Risk score"]), text=f"Risk score: {selected['Risk score']} / 100")
            st.info(f"Signals: {selected['Reasons']}")
            st.caption(
                f"Account age: {int(selected['Account age (days)'])} days · "
                f"Velocity: {int(selected['Transactions last hour'])}/hour · "
                f"Failed attempts: {int(selected['Failed attempts (24h)'])} · "
                f"New device: {'Yes' if selected['New device'] else 'No'} · "
                f"Merchant profile: {selected['Merchant risk']}"
            )
            st.caption(
                f"Case status: {case_reviews.get(case_review_key(selected_id), {}).get('status', 'Open')}. "
                "Update it from Case management."
            )

elif page == "Case management":
    st.markdown('<div class="eyebrow">RISK OPERATIONS &nbsp; / &nbsp; CASES</div>', unsafe_allow_html=True)
    st.title("Case management")
    st.markdown(
        "Record analyst decisions, keep investigation notes, and review the audit trail "
        "for transactions above the configured review threshold."
    )
    cases = data[data["Risk score"] >= review_threshold].copy().sort_values(
        ["Risk score", "Time"], ascending=[False, False]
    )
    visible_cases = cases.head(CASE_DISPLAY_LIMIT)
    open_cases = sum(
        case_reviews.get(case_review_key(transaction_id), {}).get("status", "Open") in {"Open", "Investigating"}
        for transaction_id in cases["Transaction ID"]
    )
    confirmed_cases = sum(
        case_reviews.get(case_review_key(transaction_id), {}).get("status") == "Confirmed fraud"
        for transaction_id in cases["Transaction ID"]
    )
    false_positives = sum(
        case_reviews.get(case_review_key(transaction_id), {}).get("status") == "False positive"
        for transaction_id in cases["Transaction ID"]
    )
    c1, c2, c3 = st.columns(3)
    c1.metric("Review candidates", f"{len(cases):,}")
    c2.metric("Open / investigating", f"{open_cases:,}")
    c3.metric("Confirmed / false positive", f"{confirmed_cases:,} / {false_positives:,}")
    if cases.empty:
        st.success("No transactions meet the current review threshold in this activity window.")
    else:
        case_rows = []
        for _, row in visible_cases.iterrows():
            saved = case_reviews.get(case_review_key(row["Transaction ID"]), {})
            case_rows.append(
                {
                    "Transaction ID": row["Transaction ID"],
                    "Time": row["Time"],
                    "Merchant": row["Merchant"],
                    "Location": row["Location"],
                    "Amount": row["Amount"],
                    "Currency": row["Currency"],
                    "USD amount": row["USD amount"],
                    "Risk score": row["Risk score"],
                    "Status": saved.get("status", "Open"),
                    "Analyst": saved.get("analyst", "Unassigned"),
                }
            )
        case_table = pd.DataFrame(case_rows)
        status_filter = st.selectbox(
            "Filter queue table", ["All statuses"] + REVIEW_STATUSES
        )
        if status_filter != "All statuses":
            case_table = case_table[case_table["Status"] == status_filter]
        with st.container(border=True):
            section_heading("Review queue", "Case status and analyst assignment are saved for this browser session.")
            if case_table.empty:
                st.info(f"No cases have the status “{status_filter}”.")
            else:
                case_table["Time"] = case_table["Time"].dt.strftime("%b %d · %H:%M")
                case_table["Source amount"] = format_source_amounts(case_table)
                case_table[f"Amount ({display_currency})"] = case_table["USD amount"].map(
                    lambda value: format_display_amount(value, display_currency, fx_rates)
                )
                case_table.drop(columns=["Amount", "Currency", "USD amount"], inplace=True)
                st.dataframe(dark_table(case_table), hide_index=True, width="stretch", height=280)
        st.caption("Use the selector below to open any current review candidate.")
        if len(cases) > CASE_DISPLAY_LIMIT:
            st.caption(
                f"Showing the {CASE_DISPLAY_LIMIT} highest-risk cases of {len(cases):,} candidates."
            )

        candidates = visible_cases["Transaction ID"].tolist()
        selected_id = st.selectbox("Open a case", candidates)
        selected = cases.loc[cases["Transaction ID"] == selected_id].iloc[0]
        current_record = case_reviews.get(case_review_key(selected_id), {})
        detail_col, form_col = st.columns([1, 1], gap="large")
        with detail_col:
            with st.container(border=True):
                section_heading("Transaction signals")
                st.markdown(f"**{selected['Merchant']}** · {selected['Category']}")
                source_amount, display_amount = format_currency_amounts(
                    selected["Amount"],
                    selected["Currency"],
                    selected["USD amount"],
                    display_currency,
                    fx_rates,
                )
                amount_details = f"**{source_amount}**"
                if display_amount is not None:
                    amount_details += f" · {display_amount}"
                st.write(
                    f"{selected['Location']} · {amount_details} · "
                    f"{selected['Time'].strftime('%b %d, %Y at %H:%M')}"
                )
                st.progress(
                    int(selected["Risk score"]),
                    text=f"Risk score: {selected['Risk score']} / 100",
                )
                st.info(str(selected["Reasons"]))
        with form_col:
            with st.container(border=True):
                section_heading("Investigation update")
                with st.form("case_review_form"):
                    status = st.selectbox(
                        "Case status",
                        REVIEW_STATUSES,
                        index=REVIEW_STATUSES.index(current_record.get("status", "Open")),
                    )
                    analyst = st.text_input(
                        "Analyst",
                        value=current_record.get("analyst", ""),
                        placeholder="Name or team",
                    )
                    note = st.text_area(
                        "Investigation notes",
                        value=current_record.get("note", ""),
                        placeholder="Record the evidence checked and the reason for this decision.",
                        max_chars=2000,
                    )
                    submitted = st.form_submit_button(
                        "Save case update", type="primary", width="stretch"
                    )
                if submitted:
                    if not analyst.strip():
                        st.error("Enter an analyst name or team before saving.")
                    else:
                        history = list(current_record.get("history", []))
                        history.append(
                            {
                                "Updated": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                                "Status": status,
                                "Analyst": analyst.strip(),
                                "Note": note.strip(),
                            }
                        )
                        case_reviews[case_review_key(selected_id)] = {
                            "status": status,
                            "analyst": analyst.strip(),
                            "note": note.strip(),
                            "history": history,
                        }
                        st.success("Case update saved for this session.")
        history = case_reviews.get(case_review_key(selected_id), {}).get("history", [])
        if history:
            with st.expander("Case audit trail", expanded=True):
                st.dataframe(
                    dark_table(pd.DataFrame(history[::-1])),
                    hide_index=True,
                    width="stretch",
                )

elif page == "Data & controls":
    st.markdown('<div class="eyebrow">RISK OPERATIONS &nbsp; / &nbsp; DATA & POLICY</div>', unsafe_allow_html=True)
    st.title("Data & controls")
    st.markdown(
        "Upload a transaction CSV, inspect imported data, and tune the review policy. "
        "Uploaded data stays in this Streamlit session."
    )
    upload_col, policy_col = st.columns([1.2, 1], gap="large")
    with upload_col:
        with st.container(border=True):
            section_heading("Import transactions", "CSV only · up to 50,000 rows · maximum 500 MB")
            uploaded_file = st.file_uploader(
                "Choose a transaction CSV",
                type=["csv"],
                max_upload_size=500,
                help="An Amount column is required. Other supported columns are optional.",
            )
            if uploaded_file is not None:
                imported, import_error = normalize_uploaded_csv(
                    uploaded_file, fx_rates
                )
                if import_error:
                    st.error(import_error)
                elif imported is not None:
                    st.session_state["uploaded_data"] = imported
                    st.session_state["uploaded_filename"] = uploaded_file.name
                    st.success(
                        f"Validated {len(imported):,} rows from {uploaded_file.name}. "
                        "Choose 'Uploaded CSV' in the sidebar to use it."
                    )
                    st.dataframe(
                        dark_table(imported.drop(columns=["Actual fraud"], errors="ignore").head(8)),
                        hide_index=True,
                        width="stretch",
                    )
            template = pd.DataFrame(
                [
                    {
                        "transaction_id": "TX-1001",
                        "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                        "amount": 425.50,
                        "currency": "USD",
                        "merchant": "Example Market",
                        "category": "Shopping",
                        "location": "New York, US",
                        "channel": "Online",
                        "account_age_days": 120,
                        "txns_last_hour": 2,
                        "distance_from_home_km": 18,
                        "card_present": False,
                        "failed_attempts_24h": 0,
                        "new_device": False,
                        "avg_transaction_amount": 95,
                        "merchant_risk": "Normal",
                        "actual_fraud": False,
                    }
                ]
            ).to_csv(index=False).encode("utf-8")
            st.download_button(
                "↓  Download CSV template",
                data=template,
                file_name="sentinel_transaction_template.csv",
                mime="text/csv",
                width="stretch",
            )
    with policy_col:
        with st.container(border=True):
            section_heading("Active risk policy", "Changes apply immediately across the dashboard.")
            st.metric("Monitor threshold", f"{monitor_threshold} / 100")
            st.metric("Review threshold", f"{review_threshold} / 100")
            st.markdown("---")
            st.markdown("**Risk signals used by the demo engine**")
            st.markdown(
                "- Transaction amount and typical account spend\n"
                "- Account age and transaction velocity\n"
                "- Distance from home and card-present status\n"
                "- Failed attempts and new-device activity\n"
                "- Merchant risk profile and transaction hour"
            )
            st.caption(
                "Thresholds are adjustable in the sidebar. This heuristic engine "
                "scores amounts in USD. Foreign-currency values use the daily FX feed; "
                "this remains a demonstration, not a validated fraud model."
            )
    if st.session_state.get("uploaded_data") is not None:
        saved_upload = st.session_state["uploaded_data"]
        upload_labels = saved_upload["Actual fraud"].notna().sum()
        st.caption(
            f"Loaded dataset: **{st.session_state.get('uploaded_filename', 'Uploaded CSV')}** · "
            f"{len(saved_upload):,} rows · {upload_labels:,} labelled rows."
        )
    st.info(
        "CSV schema: `amount` is required. Supported optional fields: `transaction_id`, "
        "`time`, `merchant`, `category`, `location`, `channel`, `account_age_days`, "
        "`txns_last_hour`, `distance_from_home_km`, `card_present`, `failed_attempts_24h`, "
        "`new_device`, `avg_transaction_amount`, `merchant_risk`, `currency`, and `actual_fraud`. "
        "Omit `currency` to treat amounts as USD. Amounts are converted to USD for risk scoring, "
        "then displayed in the selected currency using the latest available rates."
    )

else:
    st.markdown('<div class="eyebrow">RISK OPERATIONS &nbsp; / &nbsp; ASSESSMENT</div>', unsafe_allow_html=True)
    st.title("Assess a transaction")
    st.markdown("Run an individual transaction through the transparent demo rules engine.")
    form_col, result_col = st.columns([1, 1], gap="large")
    with form_col:
        with st.container(border=True):
            section_heading("Transaction details", "Adjust the inputs to see how individual signals affect risk.")
            transaction_currency = st.selectbox(
                "Transaction currency",
                currency_options,
                index=currency_options.index(display_currency),
                format_func=currency_label,
            )
            amount = st.number_input(
                f"Transaction amount ({transaction_currency})",
                min_value=0.0,
                max_value=100000.0,
                value=245.00,
                step=25.0,
            )
            category = st.selectbox("Transaction category", CATEGORIES)
            location = st.selectbox("Transaction location", CITIES)
            account_age = st.number_input("Account age (days)", min_value=0, max_value=10000, value=365, step=1)
            velocity = st.number_input("Other transactions in the last hour", min_value=0, max_value=100, value=1, step=1)
            distance = st.number_input("Distance from usual location (km)", min_value=0.0, max_value=20000.0, value=12.0, step=10.0)
            channel = st.selectbox("Payment channel", CHANNELS)
            failed_attempts = st.number_input("Failed attempts in the last 24 hours", min_value=0, max_value=100, value=0, step=1)
            new_device = st.checkbox("Device is new for this account")
            average_amount = st.number_input(
                f"Typical transaction amount ({transaction_currency})",
                min_value=0.0,
                max_value=100000.0,
                value=150.0,
                step=25.0,
                help="Used to flag transactions at least three times above this account baseline.",
            )
            merchant_risk = st.selectbox("Merchant risk profile", ["Low", "Normal", "High"])
            hour = st.slider("Transaction hour (local time)", min_value=0, max_value=23, value=14)
            assess = st.button("Assess transaction  →", type="primary", width="stretch")
    if assess or "assessment_result" not in st.session_state:
        amount_usd = amount / fx_rates[transaction_currency]
        average_amount_usd = average_amount / fx_rates[transaction_currency]
        score, reasons = score_transaction(
            amount=amount_usd,
            account_age_days=account_age,
            txns_last_hour=velocity,
            distance_from_home_km=distance,
            card_present=(channel == "Card present"),
            hour=hour,
            failed_attempts=failed_attempts,
            new_device=new_device,
            average_amount=average_amount_usd,
            merchant_risk=merchant_risk,
        )
        st.session_state["assessment_result"] = {
            "score": score,
            "reasons": reasons,
            "category": category,
            "location": location,
            "amount": amount,
            "currency": transaction_currency,
            "usd_amount": amount_usd,
            "channel": channel,
            "merchant_risk": merchant_risk,
        }
    result = st.session_state["assessment_result"]
    with result_col:
        with st.container(border=True):
            section_heading("Assessment result", "An explainable score from the currently active demo rules.")
            st.markdown(
                '<div style="height:16px"></div>'
                '<div class="eyebrow">COMPOSITE RISK SCORE</div>',
                unsafe_allow_html=True,
            )
            color = score_color(result["score"], monitor_threshold, review_threshold)
            st.markdown(
                f'<div style="font:800 66px Manrope,sans-serif;color:{color};'
                f'letter-spacing:-.06em;line-height:1.25">{result["score"]}'
                f'<span style="font-size:20px;color:#98A2B3;font-weight:500"> / 100</span></div>',
                unsafe_allow_html=True,
            )
            risk_name = (
                "High" if result["score"] >= review_threshold
                else "Medium" if result["score"] >= monitor_threshold else "Low"
            )
            decision_name = {"High": "Review required", "Medium": "Monitor", "Low": "Approve"}[risk_name]
            st.markdown(
                f'<span class="pill" style="color:{color};background:{color}18">{risk_name} risk</span>',
                unsafe_allow_html=True,
            )
            st.markdown(f"**Recommended action:** {decision_name}")
            st.progress(result["score"], text="Risk score")
            source_amount, display_amount = format_currency_amounts(
                result["amount"],
                result["currency"],
                result["usd_amount"],
                display_currency,
                fx_rates,
            )
            amount_details = f"**{source_amount}**"
            if display_amount is not None:
                amount_details += f" · {display_amount}"
            st.markdown(
                f"{amount_details} · {result['category']} · "
                f"{result['location']} · {result['channel']} · "
                f"{result['merchant_risk']} merchant risk"
            )
            st.markdown("---")
            section_heading("Triggered signals")
            if result["reasons"]:
                for reason in result["reasons"]:
                    st.markdown(
                        f'<div style="padding:10px 12px;margin:8px 0;border-radius:9px;'
                        f'background:#FFF7ED;border:1px solid #FDE8CC;color:#8A4B12">'
                        f'◉ &nbsp; {reason}</div>',
                        unsafe_allow_html=True,
                    )
            else:
                st.success("No elevated risk signals detected by these demo rules.")
            st.caption(
                "This demonstration is not a trained model or financial advice. "
                "Validate and calibrate any fraud controls against representative data before real-world use."
            )

st.markdown(
    f'<div style="text-align:center;color:{MUTED};font-size:12px;padding:24px 0 0">'
    'SENTINEL FRAUD INTELLIGENCE &nbsp;·&nbsp; FICTIONAL DEMO DATA &nbsp;·&nbsp; '
    f'{datetime.now().year}</div>',
    unsafe_allow_html=True,
)
