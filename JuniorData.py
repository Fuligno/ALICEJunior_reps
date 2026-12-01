"""CSV validation and inclusive historical intervals for ALICE Glance exports."""
import re
import unicodedata
import pandas as pd

JUNIOR_APPOINTMENTS = {"junior member", "juniors member", "junior members", "juniors members"}


def normalize(value):
    """Case/space/punctuation-insensitive comparisons."""
    if pd.isna(value):
        return ""
    value = unicodedata.normalize("NFKC", str(value)).casefold()
    value = re.sub(r"[^\w\s]", " ", value)
    return " ".join(value.split())


def read_csv(path, required_columns, description):
    df = pd.read_csv(path, dtype="string", encoding="utf-8-sig")
    df.columns = df.columns.str.strip()
    missing = required_columns - set(df.columns)
    if missing:
        raise ValueError(
            f"{description}: missing columns: {', '.join(sorted(missing))}"
        )
    for column in df.columns:
        df[column] = df[column].str.strip().str.replace(r"\s+", " ", regex=True)
    return df


def parse_dates(df, description):
    """Parse ISO YYYY-MM-DD dates. Empty end means open interval."""
    for column, target in (("Start Date", "_start"), ("End Date", "_end")):
        raw = df[column].fillna("")
        parsed = pd.to_datetime(
            raw.mask(raw.eq("")), format="%Y-%m-%d", errors="coerce"
        )
        bad = raw.ne("") & parsed.isna()
        if bad.any():
            examples = raw.loc[bad].head(5).tolist()
            raise ValueError(
                f"{description}: unrecognized {column} values: {examples}. "
                "Expected ISO format YYYY-MM-DD."
            )
        df[target] = parsed.dt.normalize()

    reversed_dates = (
        df["_start"].notna()
        & df["_end"].notna()
        & (df["_end"] < df["_start"])
    )
    if reversed_dates.any():
        # The CSV has one header row; DataFrame index 0 corresponds to CSV row 2.
        csv_rows = (df.index[reversed_dates] + 2).tolist()
        print(
            f"Warning: {description}: skipping {len(csv_rows)} rows with "
            "End Date earlier than Start Date "
            f"(CSV rows: {', '.join(map(str, csv_rows[:15]))}"
            f"{' ...' if len(csv_rows) > 15 else ''})."
        )
        df = df.loc[~reversed_dates].copy()

    without_start = int(df["_start"].isna().sum())
    if without_start:
        print(
            f"Warning: {description}: {without_start} rows have no Start Date "
            "and cannot be dated historically; they will be ignored."
        )
    return df


def valid_on(df, when):
    """Inclusive interval: Start Date <= when <= End Date (when End exists)."""
    when = pd.Timestamp(when)
    return df.loc[
        df["_start"].notna()
        & df["_start"].le(when)
        & (df["_end"].isna() | df["_end"].ge(when))
    ]


def reference_dates(last_day, years):
    """Same calendar day each year; Feb 29 becomes Feb 28 if necessary."""
    days = []
    for years_back in range(years - 1, -1, -1):
        year = last_day.year - years_back
        try:
            days.append(last_day.replace(year=year))
        except ValueError:
            days.append(last_day.replace(year=year, day=28))
    return days
