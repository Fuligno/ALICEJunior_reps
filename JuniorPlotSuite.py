#!/usr/bin/env python3
"""Batch membership plots from ALICE Glance employment/appointment exports."""
import argparse
import colorsys
from datetime import date
import hashlib
import json
from pathlib import Path
import re
import warnings

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import to_hex, to_rgb
from matplotlib.patches import Patch
from matplotlib.ticker import AutoMinorLocator, MaxNLocator, PercentFormatter
import numpy as np
import pandas as pd

from JuniorData import normalize, read_csv, parse_dates, valid_on, reference_dates, JUNIOR_APPOINTMENTS

CATEGORIES = ('BSc', 'MSc', 'PhD', 'Postdoc')
COLORS = dict(zip(CATEGORIES, ('#1f77b4', '#ff7f0e', '#2ca02c', '#d62728')))
MEMBERS_COLOR = '#aab7c4'


def pie_palette(categories):
    """One shared palette with scientific colors reserved and no reuse."""
    palette = dict(COLORS)
    used = {to_hex(color) for color in palette.values()} | {'#7f7f7f'}
    candidates = list(dict.fromkeys(
        to_hex(color)
        for name in ('tab10', 'tab20b', 'tab20c', 'tab20')
        for color in plt.get_cmap(name).colors
        if to_hex(color) not in used
    ))
    # Start with purple, brown, pink, olive and cyan, rather than pale
    # versions of the blue/orange/green/red scientific categories.
    preferred = iter(('#9467bd', '#8c564b', '#e377c2', '#bcbd22', '#17becf'))
    generated = 0
    for cat in sorted(set(categories) - set(palette) - {'Other'}):
        color = next(preferred, None)
        if color is not None:
            candidates.remove(color)
        elif candidates:
            # Prefer colors separated from all categories already assigned.
            def separation(color):
                rgb = np.array(to_rgb(color))
                return min(np.sum((rgb - to_rgb(other)) ** 2) for other in used)
            color = max(candidates, key=separation)
            candidates.remove(color)
        else:
            # Large category sets must not wrap around and reuse the palette.
            while True:
                hue = (generated * .618033988749895) % 1
                generated += 1
                color = to_hex(colorsys.hsv_to_rgb(hue, .65, .85))
                if color not in used:
                    break
        palette[cat] = color
        used.add(color)
    palette['Other'] = '#7f7f7f'
    return palette


def category(value):
    text = normalize(value)
    text = re.sub(r'\bp\s*h\s*d\b', 'phd', text)
    if re.search(r'\bpost\s*(?:doc\w*|doctoral)\b', text):
        return 'Postdoc'
    if re.search(r'\b(?:bachelor\w*|b\s*sc)\b', text):
        return 'BSc'
    if re.search(r'\b(?:master\w*|m\s*sc)\b', text):
        return 'MSc'
    if re.search(r'\bphd\b|\bdoctoral (?:student|candidate)', text):
        return 'PhD'
    return None


def load_inputs(employment, appointment, history, ambiguous_names='error'):
    required = {'Member Name', 'Country', 'Category'}
    app_required = {'Member', 'Appointment'}
    required |= {'Start Date', 'End Date'} if history else {'Status'}
    app_required |= {'Start Date', 'End Date'} if history else {'Status'}
    members = read_csv(employment, required, 'Employment')
    apps = read_csv(appointment, app_required, 'Appointment')
    if history:
        members = parse_dates(members, 'Employment')
        apps = parse_dates(apps, 'Appointment')
    # Keep punctuation in names: avoid conflating O'Neil with O Neil.
    for frame, name_col in ((members, 'Member Name'), (apps, 'Member')):
        frame['_name'] = frame[name_col].fillna('').str.normalize('NFKC').str.casefold()
    members = members.loc[members['_name'].ne('')].copy()
    apps = apps.loc[apps['_name'].ne('')].copy()
    members['_person'] = 'name:' + members['_name']
    ambiguous = set()
    if 'Person ID' in members:
        ids = members['Person ID'].fillna('')
        known = members.loc[ids.ne(''), ['_name', 'Person ID']].drop_duplicates()
        counts = known.groupby('_name')['Person ID'].nunique()
        ambiguous = set(counts[counts.gt(1)].index)
        if ambiguous and ambiguous_names == 'error':
            raise ValueError('Ambiguous member names with different Person IDs; appointment matching requires an unambiguous name. Use --ambiguous-names skip to exclude their Junior appointments while retaining members with known Person IDs.')
        lookup = known.loc[~known['_name'].isin(ambiguous)].drop_duplicates('_name').set_index('_name')['Person ID']
        ids = ids.mask(ids.eq(''), members['_name'].map(lookup)).fillna('')
        members.loc[ids.ne(''), '_person'] = 'id:' + ids[ids.ne('')]
        unresolved = members['_name'].isin(ambiguous) & ids.eq('')
        if unresolved.any():
            warnings.warn(f'Skipping {int(unresolved.sum())} employment rows with an ambiguous name and no Person ID; these rows cannot be deduplicated safely.', stacklevel=2)
            members = members.loc[~unresolved].copy()
    members['Country'] = members['Country'].fillna('').replace('', 'Unknown')
    # Canonicalize BEFORE any snapshot, country enumeration or aggregation.
    members['Country'] = members['Country'].map(canonical_country)
    # Also coalesce case/whitespace variants of unrecognized country names.
    country_names = {}
    members['Country'] = members['Country'].map(lambda c: country_names.setdefault(normalize(c), c))
    apps = apps.loc[apps['Appointment'].map(normalize).isin(JUNIOR_APPOINTMENTS)].copy()
    if apps.empty:
        raise ValueError('No Junior appointments found in appointment export.')
    if not set(apps['_name']) & set(members['_name']):
        raise ValueError('No Junior appointment names match employment names.')
    excluded = apps['_name'].isin(ambiguous)
    if excluded.any():
        warnings.warn(f'Skipping {int(excluded.sum())} Junior appointment rows for {apps.loc[excluded, "_name"].nunique()} ambiguous names; employment records with known Person IDs are retained in member totals. Junior counts may be underestimated.', stacklevel=2)
        apps = apps.loc[~excluded].copy()
    return members, apps


def snapshot(members, apps, when, history, phd_column, missing_phd):
    if history:
        active = valid_on(members, when).sort_values('_start', ascending=False, kind='stable')
        junior_apps = valid_on(apps, when)
    else:
        active = members.loc[members['Status'].map(normalize).eq('active')].copy()
        junior_apps = apps.loc[apps['Status'].map(normalize).eq('active')]
        # Prefer the most recent employment when dates are available.
        if 'Start Date' in active:
            active['_sort'] = pd.to_datetime(active['Start Date'], format='%Y-%m-%d', errors='raise')
            active = active.sort_values('_sort', ascending=False, kind='stable')
    # Resolve duplicate jobs BEFORE country filtering, so global and country totals agree.
    active = active.drop_duplicates('_person').copy()
    active['_junior'] = active['_name'].isin(junior_apps['_name'])
    active['_category'] = active['Category'].map(category)
    postdocs = active['_junior'] & active['_category'].eq('Postdoc')
    if postdocs.any():
        raw = active.loc[postdocs, phd_column] if phd_column in active else pd.Series('', index=active.index[postdocs])
        dates = pd.to_datetime(raw.replace('', pd.NA), format='%Y-%m-%d', errors='coerce')
        if (raw.fillna('').ne('') & dates.isna()).any():
            raise ValueError(f'Invalid ISO date in {phd_column}.')
        # Glance categories can themselves explicitly encode the five-year limit.
        encoded = active.loc[postdocs, 'Category'].str.contains(r'(?:<=|≤)\s*5|(?:up to|within)\s*5', case=False, regex=True, na=False)
        unknown = dates.isna() & ~encoded
        if unknown.any() and missing_phd == 'error':
            raise ValueError(f'{int(unknown.sum())} Junior postdocs lack {phd_column} and an explicit <=5-year category. Supply the PhD date or use --postdoc-without-date appointment to trust Junior appointment eligibility.')
        if unknown.any():
            warnings.warn('Postdocs without a PhD date: trusting Junior appointment eligibility (<=5 years).', stacklevel=2)
        eligible = encoded.copy()
        if dates.notna().any():
            # Inclusive fifth anniversary, using calendar years (including leap years).
            anniversaries = dates.map(lambda d: d + pd.DateOffset(years=5) if pd.notna(d) else pd.NaT)
            eligible.loc[dates.notna()] = (dates.le(pd.Timestamp(when)) & anniversaries.ge(pd.Timestamp(when)))[dates.notna()]
        if missing_phd == 'appointment':
            eligible |= unknown
        active.loc[eligible.index[~eligible], '_category'] = None
    active['_scientific'] = active['_junior'] & active['_category'].notna()
    return active


def summary(active):
    counts = active.groupby('Country').size().rename('Active members').to_frame()
    for cat in CATEGORIES:
        counts[cat] = active.loc[active['_scientific'] & active['_category'].eq(cat)].groupby('Country').size().reindex(counts.index, fill_value=0)
    counts['Scientific Juniors'] = counts[list(CATEGORIES)].sum(axis=1)
    return counts.sort_values(['Active members'], ascending=False, kind='stable')


# Explicit geographic policy: UN M49-style placement (Russia in Europe;
# Turkey, Cyprus, Armenia, Azerbaijan, Georgia, Kazakhstan in Asia).
CONTINENT_COUNTRIES = {
    'Europe': 'Albania|Austria|Belarus|Belgium|Bulgaria|Croatia|Czech Republic|Czechia|Denmark|Estonia|Finland|France|Germany|Greece|Hungary|Iceland|Ireland|Italy|Latvia|Lithuania|Luxembourg|Malta|Montenegro|Netherlands|North Macedonia|Norway|Poland|Portugal|Romania|Russia|Russian Federation|Serbia|Slovakia|Slovak Republic|Slovenia|Spain|Sweden|Switzerland|Ukraine|United Kingdom|UK|United Kingdom of Great Britain and Northern Ireland|Bosnia and Herzegovina|Moldova',
    'Asia': 'Armenia|Azerbaijan|Bangladesh|China|China, People’s Republic of|Cyprus|Georgia|India|Indonesia|Iran|Israel|Japan|Kazakhstan|Korea|South Korea|Republic of Korea|Korea, Republic of|Malaysia|Mongolia|Nepal|Pakistan|Philippines|Saudi Arabia|Singapore|Sri Lanka|Taiwan|Thailand|Turkey|Türkiye|Turkiye|Uzbekistan|Vietnam',
    'Africa': 'Algeria|Egypt|Ghana|Kenya|Madagascar|Morocco|Nigeria|South Africa|Tunisia|Zambia|Zimbabwe',
    'North America': 'Canada|Cuba|Mexico|United States|United States of America|USA|Costa Rica',
    'South America': 'Argentina|Bolivia|Brazil|Chile|Colombia|Ecuador|Paraguay|Peru|Uruguay|Venezuela',
    'Oceania': 'Australia|New Zealand',
}
CONTINENTS = {normalize(c): region for region, countries in CONTINENT_COUNTRIES.items() for c in countries.split('|')}


# Explicit synonyms only: never use fuzzy matching or merge historical states
# (e.g. Czechoslovakia) into a present-day country.
COUNTRY_SYNONYMS = {
    'Slovakia': ('Slovak Republic',),
    'Czech Republic': ('Czechia',),
    'United Kingdom': ('UK', 'U.K.', 'United Kingdom of Great Britain and Northern Ireland'),
    'United States': ('United States of America', 'USA', 'U.S.A.', 'US', 'U.S.'),
    'Russia': ('Russian Federation',),
    'South Korea': ('Korea', 'Republic of Korea', 'Korea, Republic of'),
    'Turkey': ('Türkiye', 'Turkiye'),
    'China': ('China, People’s Republic of', "China, People's Republic of", "People's Republic of China", 'People’s Republic of China'),
    'Iran': ('Iran, Islamic Republic of', 'Islamic Republic of Iran'),
    'Moldova': ('Republic of Moldova', 'Moldova, Republic of'),
    'Bolivia': ('Bolivia, Plurinational State of', 'Plurinational State of Bolivia'),
    'Venezuela': ('Venezuela, Bolivarian Republic of', 'Bolivarian Republic of Venezuela'),
    'Vietnam': ('Viet Nam',),
}
COUNTRY_LABELS = {
    normalize(c): c
    for countries in CONTINENT_COUNTRIES.values() for c in countries.split('|')
}
COUNTRY_LABELS.update({
    normalize(alias): canonical
    for canonical, aliases in COUNTRY_SYNONYMS.items()
    for alias in (canonical, *aliases)
})


def canonical_country(value):
    """Give known synonyms one stable label for every plot and CSV summary."""
    if pd.isna(value) or not str(value).strip():
        return 'Unknown'
    label = ' '.join(str(value).split())
    return COUNTRY_LABELS.get(normalize(label), label)


def continent_summary(table, overrides):
    lookup = dict(CONTINENTS)
    canonical_overrides = {}
    for country, region in overrides.items():
        key = normalize(canonical_country(country))
        if key in canonical_overrides and canonical_overrides[key] != region:
            raise ValueError(f'Conflicting continent overrides for {canonical_country(country)}.')
        canonical_overrides[key] = region
    lookup.update(canonical_overrides)
    keys = [normalize(canonical_country(c)) for c in table.index]
    missing = [c for c, key in zip(table.index, keys) if key not in lookup]
    if missing:
        raise ValueError('Unmapped countries for continent aggregation: ' + ', '.join(missing) + '. Supply --continent-map JSON (country: continent).')
    regional = table.groupby([lookup[key] for key in keys]).sum()
    regional = regional.sort_values('Active members', ascending=False, kind='stable')
    return pd.concat([pd.DataFrame([table.sum()], index=['ALICE total']), regional])


def filename(country):
    slug = re.sub(r'[^a-z0-9]+', '_', normalize(country)).strip('_') or 'country'
    return slug + '_' + hashlib.sha256(country.encode()).hexdigest()[:8]


def prune_country_plots(directory, countries, known_countries):
    """Remove obsolete generated country PNGs, retaining unrelated files."""
    keep = {filename(c) + '.png' for c in countries}
    candidates = set(known_countries)
    for canonical, aliases in COUNTRY_SYNONYMS.items():
        candidates.update((canonical, *aliases))
    for country in candidates:
        name = filename(country) + '.png'
        if name not in keep:
            (directory / name).unlink(missing_ok=True)


def root_style(ax, right=False):
    ax.tick_params(which='both', direction='in', top=True, right=right, labelsize=12)
    ax.tick_params(which='major', length=7)
    ax.tick_params(which='minor', length=4)
    ax.yaxis.set_minor_locator(AutoMinorLocator())
    for spine in ax.spines.values():
        spine.set_linewidth(1.2)


def inside_label(ax, scope, when, extra=''):
    ax.text(.035, .965, 'ALICE', transform=ax.transAxes, va='top', fontsize=19, fontweight='bold')
    ax.text(.035, .89, f'{scope}\nData as of {when:%Y-%m-%d}' + (f'\n{extra}' if extra else ''), transform=ax.transAxes, va='top', fontsize=12)


def save(fig, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200, bbox_inches='tight')
    plt.close(fig)


def history_plot(table, scope, when, path):
    fig, ax = plt.subplots(figsize=(11, 7))
    root_style(ax, right=True)
    ax.plot(table['Year'], table['Active members'], '-o', color='#4477aa', label='Active members', markersize=4)
    ax.plot(table['Year'], table['Scientific Juniors'], '-s', color='#cc3311', label='Scientific Juniors', markersize=4)
    ax.set_ylim(0, max(1, table['Active members'].max()) * 1.48)
    ax.set_xlabel(f'Year (snapshot on {when:%d/%m} each year)', fontsize=14)
    ax.set_ylabel('Number of members', fontsize=14)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    inside_label(ax, scope, when)
    ax.legend(loc='upper right', frameon=False)
    save(fig, path)


def pie_plot(active, scope, when, path, palette, small_categories):
    juniors = active.loc[active['_junior']].copy()
    # Pies retain all Junior appointments, as in JuniorEmplymentPlot.py.
    juniors['_pie'] = juniors['Category'].fillna('Unknown').map(lambda c: category(c) or c)
    juniors.loc[juniors['_pie'].isin(small_categories), '_pie'] = 'Other'
    counts = juniors['_pie'].value_counts().reindex(palette, fill_value=0)
    counts = counts[counts.gt(0)]
    fig, ax = plt.subplots(figsize=(12, 8))
    if counts.empty:
        ax.text(.5, .5, 'No active Junior members', ha='center', transform=ax.transAxes, fontsize=18)
    else:
        wedges, _, _ = ax.pie(counts, labels=None, autopct=lambda p: f'{p:.1f}%' if p >= 2 else '', startangle=140,
                             colors=[palette[c] for c in counts.index], pctdistance=.85,
                             textprops={'fontsize': 18, 'fontweight': 'bold'})
        ax.legend(wedges, [f'{c} ({n})' for c, n in counts.items()], loc='center left', bbox_to_anchor=(1, 0, .5, 1), fontsize=20)
    ax.text(.02, 1.02, f'{scope} — {len(active)} active members\nData as of {when:%Y-%m-%d}', transform=ax.transAxes, fontsize=14)
    ax.axis('equal')
    save(fig, path)


def bar_plot(table, when, path, percentages=False, regions=False):
    fig, frame = plt.subplots(figsize=(max(12, .50 * len(table)), 8))
    # Reserve a header INSIDE the enclosing plot frame, including at 100%.
    frame.set_xticks([])
    frame.set_yticks([])
    frame.patch.set_alpha(0)
    ax = frame.inset_axes([0, 0, 1, .76])
    root_style(ax, right=not percentages)
    x = np.arange(len(table))
    ax.bar(x - .19, table['Active members'], width=.36, color=MEMBERS_COLOR, edgecolor='black', linewidth=.5)
    handles = [Patch(facecolor=MEMBERS_COLOR, edgecolor='black', label='Active members')]
    count_limit = max(1, table['Active members'].max()) * 1.5
    ax.set_ylim(0, count_limit)
    ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set_ylabel('Active members', fontsize=14)
    if percentages:
        # Draw both bars on ONE axes. A twinx axes over an inset can cover
        # the member bars with its background on some Matplotlib versions.
        # Map the percentage scale to the same vertical plotting extent.
        other = ax.secondary_yaxis('right', functions=(
            lambda count: 100 * count / count_limit,
            lambda percent: percent * count_limit / 100,
        ))
        root_style(other)
        other.yaxis.set_major_formatter(PercentFormatter(100))
        other.set_ylabel('Scientific Juniors (% of active members)', fontsize=14)
        bottom = np.zeros(len(table))
        for cat in CATEGORIES:
            values = (100 * table[cat] / table['Active members'].replace(0, np.nan)).fillna(0).to_numpy()
            ax.bar(x + .19, values * count_limit / 100,
                   bottom=bottom * count_limit / 100, width=.36,
                   color=COLORS[cat], edgecolor='black', linewidth=.4)
            bottom += values
            handles.append(Patch(facecolor=COLORS[cat], label=cat))
    else:
        ax.bar(x + .19, table['Scientific Juniors'], width=.36, color='#4477aa', edgecolor='black', linewidth=.5)
        handles.append(Patch(facecolor='#4477aa', label='Scientific Juniors'))
    ax.set_xticks(x, table.index, rotation=60 if len(table) > 10 else 35, ha='right')
    ax.set_xlim(-.7, len(table) - .3)
    ax.set_xlabel('Geographic area' if regions else 'Country', fontsize=14)
    inside_label(frame, 'Membership by geographic area' if regions else 'Membership by country', when)
    frame.legend(handles=handles, loc='upper right', frameon=False, ncol=3 if percentages else 1, fontsize=11)
    fig.subplots_adjust(bottom=.28, left=.08, right=.91)
    save(fig, path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('employment_csv')
    parser.add_argument('appointment_csv')
    parser.add_argument('--date', required=True, type=date.fromisoformat, help='Data reference date, YYYY-MM-DD (also last history point).')
    parser.add_argument('--years', type=int, default=20)
    parser.add_argument('--output-dir', type=Path, default=Path('plots'))
    parser.add_argument('--only', choices=['all', 'history', 'pies', 'bars'], default='all')
    parser.add_argument('--phd-date-column', default='PhD Date')
    parser.add_argument('--postdoc-without-date', choices=['error', 'appointment'], default='error', help='Explicitly trust Junior appointment eligibility if no PhD date/<=5 category exists.')
    parser.add_argument('--ambiguous-names', choices=['error', 'skip'], default='error', help='Skip ambiguous Junior appointments; keep members with known Person IDs in totals. Junior counts may be underestimated.')
    parser.add_argument('--continent-map', type=Path, help='JSON mapping country names to geographic areas; extends/overrides defaults.')
    args = parser.parse_args()
    if not 1 <= args.years <= args.date.year:
        parser.error('--years must be between 1 and the reference year')
    history = args.only in ('all', 'history')
    try:
        members, apps = load_inputs(args.employment_csv, args.appointment_csv, history, args.ambiguous_names)
        dates = reference_dates(args.date, args.years) if history else [args.date]
        snapshots = [snapshot(members, apps, d, history, args.phd_date_column, args.postdoc_without_date) for d in dates]
        current = snapshots[-1]
        if current.empty:
            raise ValueError('No active members on reference date.')
        # Select country outputs using the final reference-date snapshot.
        # Global history still describes the full collaboration on each date.
        countries = sorted(current['Country'].unique(), key=str.casefold)
        known_countries = set(members['Country'])
        out = args.output_dir
        if history:
            records = []
            for d, frame in zip(dates, snapshots):
                tab = summary(frame)
                for scope in ['ALICE total'] + countries:
                    row = tab.sum() if scope == 'ALICE total' else tab.loc[scope] if scope in tab.index else pd.Series(0, index=tab.columns)
                    records.append({'Scope': scope, 'Date': d.isoformat(), 'Year': d.year, **row.to_dict()})
            combined = pd.DataFrame(records)
            (out / 'history').mkdir(parents=True, exist_ok=True)
            combined.to_csv(out / 'history' / 'counts.csv', index=False)
            for scope, table in combined.groupby('Scope', sort=False):
                history_plot(table, scope, args.date, out / 'history' / ('all.png' if scope == 'ALICE total' else filename(scope) + '.png'))
            prune_country_plots(out / 'history', countries, known_countries)
        if args.only in ('all', 'pies'):
            global_cats = current.loc[current['_junior'], 'Category'].fillna('Unknown').map(lambda c: category(c) or c).value_counts()
            # Small OTHER categories are grouped globally, never independently by country.
            small = set(global_cats[(global_cats <= 5) & ~global_cats.index.isin(CATEGORIES)].index)
            other_cats = sorted(set(global_cats.index) - set(CATEGORIES) - small - {'Other'})
            palette = pie_palette(other_cats)
            pie_plot(current, 'ALICE total', args.date, out / 'pies' / 'all.png', palette, small)
            for country in countries:
                pie_plot(current.loc[current['Country'].eq(country)], country, args.date, out / 'pies' / (filename(country) + '.png'), palette, small)
            prune_country_plots(out / 'pies', countries, known_countries)
        if args.only in ('all', 'bars'):
            tab = summary(current)
            overrides = json.loads(args.continent_map.read_text()) if args.continent_map else {}
            regional = continent_summary(tab, overrides)
            bar_plot(tab, args.date, out / 'bars' / 'country_counts.png')
            bar_plot(tab, args.date, out / 'bars' / 'country_percentages.png', percentages=True)
            bar_plot(regional, args.date, out / 'bars' / 'continent_percentages.png', percentages=True, regions=True)
            tab.to_csv(out / 'bars' / 'country_counts.csv')
            regional.to_csv(out / 'bars' / 'continent_counts.csv')
        print(f'Plots saved in {out.resolve()}')
    except (ValueError, KeyError) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    main()
