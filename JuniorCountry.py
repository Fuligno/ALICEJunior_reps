import argparse
import re
import unicodedata

import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator, PercentFormatter


PERCENT_COLOR = "#4477AA"
MEMBERS_COLOR = "#AAB7C4"
HIGHLIGHT_PERCENT_COLOR = "#CC3311"
HIGHLIGHT_MEMBERS_COLOR = "#EEAA33"


def normalize(value):
    """Normalize case, whitespace and punctuation for comparisons."""
    if pd.isna(value):
        return ""

    value = unicodedata.normalize("NFKC", str(value)).casefold()
    value = re.sub(r"[^\w\s]", " ", value)
    return " ".join(value.split())


def is_scientific_category(value):
    category = normalize(value)

    # Also recognize dotted variants such as "Ph.D. students".
    category = re.sub(r"\bp\s+h\s+d\b", "phd", category)
    category = re.sub(r"\bph\s+d\b", "phd", category)

    patterns = (
        r"\bbachelors?\b",
        r"\bmasters?\b",
        r"\bphd\b",
        r"\bdoctoral students?\b",
        r"\bdoctoral candidates?\b",
        r"\bpost\s*docs?\b",
        r"\bpost\s*doctoral\b",
        r"\bpostdoctorates?\b",
    )

    return any(re.search(pattern, category) for pattern in patterns)


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Plot active ALICE members and scientific Junior percentages "
            "by country."
        )
    )
    parser.add_argument(
        "employed_file",
        help="CSV exported from the ALICE Glance employment search.",
    )
    parser.add_argument(
        "juniors_file",
        help="CSV exported from the ALICE Glance appointment search.",
    )
    parser.add_argument(
        "--country",
        help='Country to highlight, e.g. Italy or "United Kingdom".',
    )
    parser.add_argument(
        "--output",
        default="alice_scientific_juniors_by_country.png",
        help="Output plot filename.",
    )
    parser.add_argument(
        "--summary",
        default="alice_scientific_juniors_by_country.csv",
        help="Output summary CSV filename.",
    )
    parser.add_argument(
        "--no-show",
        action="store_true",
        help="Save without opening an interactive window.",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    members = pd.read_csv(
        args.employed_file,
        usecols=["Member Name", "Category", "Status", "Country"],
        dtype="string",
    )
    juniors = pd.read_csv(
        args.juniors_file,
        usecols=["Member", "Appointment", "Status"],
        dtype="string",
    )

    for frame in (members, juniors):
        for column in frame.columns:
            frame[column] = (
                frame[column]
                .str.strip()
                .str.replace(r"\s+", " ", regex=True)
            )

    # Use normalized names for matching, retaining their punctuation.
    def member_key(series):
        return series.str.normalize("NFKC").str.casefold()

    members["_member_key"] = member_key(members["Member Name"])
    juniors["_member_key"] = member_key(juniors["Member"])

    members = (
        members.loc[
            members["Status"].map(normalize).eq("active")
            & members["_member_key"].fillna("").ne("")
        ]
        .drop_duplicates(subset="_member_key", keep="first")
        .copy()
    )

    juniors = (
        juniors.loc[
            juniors["Appointment"].map(normalize).isin(
                {"juniors member", "junior member"}
            )
            & juniors["Status"].map(normalize).eq("active")
            & juniors["_member_key"].fillna("").ne("")
        ]
        .drop_duplicates(subset="_member_key", keep="first")
        .copy()
    )

    if members.empty:
        raise SystemExit("No active members found in the employment CSV.")

    if juniors.empty:
        raise SystemExit(
            "No active Junior appointments found. "
            "Check the Appointment and Status values in the appointment CSV."
        )

    members["Country"] = members["Country"].fillna("Unknown")
    members.loc[members["Country"].eq(""), "Country"] = "Unknown"

    junior_members = pd.merge(
        members,
        juniors[["_member_key"]],
        on="_member_key",
        how="inner",
        validate="one_to_one",
    )

    if junior_members.empty:
        raise SystemExit(
            "No matching members between the two CSV files. "
            "Check Member Name in the employment file and "
            "Member in the appointment file."
        )

    scientific_mask = junior_members["Category"].map(is_scientific_category)
    scientific_juniors = junior_members.loc[scientific_mask]

    print("\nJunior categories and scientific classification:")
    for category, count in junior_members["Category"].value_counts(
        dropna=False
    ).items():
        classification = (
            "included" if is_scientific_category(category) else "excluded"
        )
        print(f"  {category}: {count} ({classification})")

    if scientific_juniors.empty:
        raise SystemExit(
            "\nNo scientific Junior categories recognized. "
            "Check the categories printed above and adjust "
            "is_scientific_category() to match the CSV."
        )

    # Percentage denominator: all active members of the country.
    summary = (
        members.groupby("Country")
        .size()
        .rename("Active members")
        .to_frame()
    )

    scientific_counts = scientific_juniors.groupby("Country").size()
    summary["Scientific Juniors"] = (
        scientific_counts.reindex(summary.index, fill_value=0).astype(int)
    )
    summary["Scientific Juniors (%)"] = (
        100 * summary["Scientific Juniors"] / summary["Active members"]
    )

    summary = summary.sort_index(key=lambda index: index.str.casefold())

    reference_country = None
    if args.country:
        country_lookup = {
            normalize(country): country for country in summary.index
        }
        reference_country = country_lookup.get(normalize(args.country))

        if reference_country is None:
            raise SystemExit(
                f"Country '{args.country}' not found.\n"
                f"Available countries: {', '.join(summary.index)}"
            )

    countries = summary.index.tolist()
    x = list(range(len(countries)))
    width = 0.38

    percent_colors = [
        HIGHLIGHT_PERCENT_COLOR
        if country == reference_country
        else PERCENT_COLOR
        for country in countries
    ]
    members_colors = [
        HIGHLIGHT_MEMBERS_COLOR
        if country == reference_country
        else MEMBERS_COLOR
        for country in countries
    ]

    # Dedicated space for the legend, beside the plotting area.
    plot_width = max(12, 0.48 * len(countries))
    fig = plt.figure(figsize=(plot_width + 4.5, 8), layout="constrained")
    grid = fig.add_gridspec(
        1, 2,
        width_ratios=[plot_width, 4.5],
        wspace=0.08,
    )

    ax_percent = fig.add_subplot(grid[0, 0])
    ax_members = ax_percent.twinx()
    ax_legend = fig.add_subplot(grid[0, 1])
    ax_legend.axis("off")

    ax_percent.bar(
        [position - width / 2 for position in x],
        summary["Scientific Juniors (%)"],
        width=width,
        color=percent_colors,
        edgecolor="white",
        linewidth=0.5,
    )

    ax_members.bar(
        [position + width / 2 for position in x],
        summary["Active members"],
        width=width,
        color=members_colors,
        edgecolor="white",
        linewidth=0.5,
    )

    ax_percent.set_title(
        "ALICE active members and scientific Juniors by country",
        fontsize=17,
        pad=20,
    )
    ax_percent.set_xlabel("Country", fontsize=14)
    ax_percent.set_ylabel(
        "Scientific Juniors (% of active members)",
        fontsize=14,
    )
    ax_members.set_ylabel("Active members", fontsize=14, labelpad=12)

    ax_percent.set_xticks(x)
    ax_percent.set_xticklabels(
        countries,
        rotation=60,
        ha="right",
        fontsize=11,
    )
    ax_percent.set_xlim(-0.7, len(countries) - 0.3)

    ax_percent.set_ylim(0, 100)
    ax_percent.yaxis.set_major_formatter(PercentFormatter(xmax=100))

    ax_members.set_ylim(0, summary["Active members"].max() * 1.10)
    ax_members.yaxis.set_major_locator(MaxNLocator(integer=True))

    ax_percent.set_axisbelow(True)
    ax_percent.grid(axis="y", alpha=0.25)
    ax_members.grid(False)

    legend_handles = [
        Patch(
            facecolor=PERCENT_COLOR,
            label="Scientific Juniors (%)",
        ),
        Patch(
            facecolor=MEMBERS_COLOR,
            label="Active members",
        ),
    ]

    if reference_country is not None:
        position = countries.index(reference_country)
        reference = summary.loc[reference_country]

        # No numeric annotations: only the two dashed reference lines.
        ax_percent.axhline(
            float(reference["Scientific Juniors (%)"]),
            color=HIGHLIGHT_PERCENT_COLOR,
            linestyle="--",
            linewidth=1.5,
            alpha=0.9,
        )
        ax_members.axhline(
            int(reference["Active members"]),
            color=HIGHLIGHT_MEMBERS_COLOR,
            linestyle="--",
            linewidth=1.5,
            alpha=0.9,
        )

        ax_percent.get_xticklabels()[position].set_fontweight("bold")

        legend_handles.extend([
            Patch(
                facecolor=HIGHLIGHT_PERCENT_COLOR,
                label=f"{reference_country}:\nScientific Juniors (%)",
            ),
            Patch(
                facecolor=HIGHLIGHT_MEMBERS_COLOR,
                label=f"{reference_country}:\nActive members",
            ),
        ])

    ax_legend.legend(
        handles=legend_handles,
        loc="center left",
        frameon=False,
        fontsize=12,
        labelspacing=1.4,
    )

    summary.to_csv(args.summary, float_format="%.2f")
    fig.savefig(args.output, dpi=300, bbox_inches="tight")

    print("\n", summary.to_string(float_format=lambda value: f"{value:.2f}"))
    print(f"\nPlot saved to: {args.output}")
    print(f"Summary saved to: {args.summary}")

    if not args.no_show:
        plt.show()

    plt.close(fig)


if __name__ == "__main__":
    main()