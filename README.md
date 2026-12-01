# ALICE Junior membership plots

The original scripts remain available unchanged. `JuniorPlotSuite.py` generates
all requested plots without opening interactive windows, using Matplotlib with
ROOT-like ticks, internal legends and annotations for histories and bars.
Pies retain the existing visual style and external legend.

```bash
python -m pip install -r requirements.txt
python JuniorPlotSuite.py employment.csv appointments.csv --date 2026-12-01
```

`--date` is mandatory: use the actual reference date of the exports, not the day
on which you happen to run the script. The default output is `plots/`:

| Folder | PNG outputs |
| --- | --- |
| `history/` | Global and every country: active members and scientific Junior counts, 20 annual snapshots ending on `--date` |
| `pies/` | Global and every country: employment-category composition of active Junior appointments |
| `bars/` | Country member/Junior counts; country members/stacked Junior percentages; continent members/stacked Junior percentages with ALICE total first |

CSV summaries accompany histories and bars. Country filenames have a short hash
to avoid overwrites from country names with similar punctuation.

## Input and counting rules

Use complete Glance employment and appointment exports, including inactive/past
records when generating history. These scripts cannot reconstruct missing past
records from an active-only export. The employment export defines the membership
population, matching the existing scripts; this is not a separate official
membership register.

| Export | Required columns for history (`--only history` or default `all`) | Required columns for snapshots (`--only pies` or `bars`) |
| --- | --- | --- |
| Employment | `Member Name`, `Country`, `Category`, `Start Date`, `End Date` | `Member Name`, `Country`, `Category`, `Status` |
| Appointment | `Member`, `Appointment`, `Start Date`, `End Date` | `Member`, `Appointment`, `Status` |

`Person ID` is used for deduplication when present; names link appointments to
employment, as in the existing scripts. Ambiguous names with different IDs cause
an error. Missing IDs are recovered from other rows of the same unambiguous name.
Duplicate jobs count once, choosing the most recently started valid employment
before assigning the country or category. Without dates in snapshot mode, the
first active row wins. Country means employment country, not nationality.

History uses inclusive `Start Date <= snapshot <= End Date`, with blank end dates
open. Dates use ISO `YYYY-MM-DD`. Missing starts are ignored with a warning;
reversed intervals are skipped with a warning, following the previous historical
script. Malformed dates fail. Current `Status` is ignored in history mode.
Snapshots without history use `Status = Active`; their `--date` only labels the
export and does not reconstruct a different reference date.

A scientific Junior must have a valid Junior appointment and an employment
category BSc/Bachelor, MSc/Master, PhD/doctoral student, or eligible Postdoc.
Postdoc matching is checked before PhD matching. Eligibility is inclusive of the
fifth PhD anniversary and excludes future PhD dates. Supply ISO PhD dates in
`PhD Date` or select another column using `--phd-date-column`. An explicit
`Postdoc (<= 5 years after PhD)` category also supplies eligibility when no PhD
date exists. If neither is available the program fails with an explanation.
Only if the Junior appointment already guarantees the five-year rule, use:

```bash
python JuniorPlotSuite.py employment.csv appointments.csv --date 2026-12-01 \
  --postdoc-without-date appointment
```

This option explicitly trusts appointment eligibility for undated postdocs; it
does not override a known PhD date. No five-year cutoff is inferred from the
employment start date.

Pies include **all Junior appointments**, including non-scientific categories,
as in `JuniorEmplymentPlot.py`. The four scientific categories retain fixed
colors across every pie and stacked bar. Additional categories with at most five
members globally are grouped as `Other`; this decision is shared across all
countries. Percentages in pies are relative to Junior appointments, whereas bar
percentages use **all active members** as denominator. Each colored block is
`100 * category count / active members`; the complete stack is the scientific
Junior percentage. The right axis runs from 0 to 100. Countries with no current
members/Juniors still receive a pie with a zero-members/empty annotation when
present in the employment file; bar plots contain currently represented countries.

Countries are sorted by decreasing active membership in both bar versions.
Continents aggregate counts before calculating percentages. The first group is
ALICE total, followed by continents sorted by active membership. Geographic
placement follows an explicit UN M49-style policy: Russia in Europe; Turkey,
Cyprus, Armenia, Azerbaijan, Georgia and Kazakhstan in Asia. North America
includes Central America and the Caribbean. Country spellings not in the mapping
cause a clear error, rather than disappearing from the total. Extend or override
it with a JSON file:

```json
{"Unknown": "Unspecified", "Türkiye": "Asia"}
```

```bash
python JuniorPlotSuite.py employment.csv appointments.csv --date 2026-12-01 \
  --only bars --continent-map continents.json
```

Use `--only history`, `--only pies`, or `--only bars` to generate a subset;
`--years` changes the number of historical points and `--output-dir` the destination.

## Validation

```bash
python -m unittest -v test_junior_plots.py
```

Tests use synthetic exports to check overlapping jobs, historical country changes,
expired appointments, the inclusive five-year cutoff, missing PhD dates,
continent totals, category aliases, leap-year dates and full PNG/CSV generation.
Real export data are not included in this repository.
