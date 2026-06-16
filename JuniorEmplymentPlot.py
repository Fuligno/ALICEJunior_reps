import argparse
import pandas as pd
import matplotlib.pyplot as plt


OUTPUT_IMAGE = "alice_junior_categories_pie.png"
OUTPUT_SUMMARY = "alice_junior_categories_summary.txt"

MIN_CATEGORY_SIZE = 5
MIN_PERCENT_LABEL = 2.0


def parse_args():
    parser = argparse.ArgumentParser(
        description="Plot the category distribution of active ALICE Junior members."
    )

    parser.add_argument(
        "employed_file",
        help="CSV file exported from the ALICE Glance employment search.",
        #Blanck search in ALICE Glance on the following site:
        #https://alice-glance.cern.ch/alice/membership/members/search_employment.php
    )

    parser.add_argument(
        "juniors_file",
        help="CSV file exported from the ALICE Glance appointment search.",
        #Blanck search in ALICE Glance on the following site:
        ##https://alice-glance.cern.ch/alice/membership/members/search_appointment.php
    )

    return parser.parse_args()


args = parse_args()

members = pd.read_csv(
    args.employed_file,
    usecols=["Member Name", "Category", "Status"],
)

juniors = pd.read_csv(
    args.juniors_file,
    usecols=["Member", "Appointment", "Status"],
)

members = (
    members[members["Status"] == "Active"]
    .drop_duplicates(subset=["Member Name"], keep="first")
)

juniors = (
    juniors[
        (juniors["Appointment"] == "Juniors member")
        & (juniors["Status"] == "Active")
    ]
    .drop_duplicates(subset=["Member"], keep="first")
)

junior_members = pd.merge(
    juniors,
    members,
    left_on="Member",
    right_on="Member Name",
    how="inner",
)

category_counts = junior_members["Category"].value_counts()

small_categories = category_counts <= MIN_CATEGORY_SIZE
other_count = category_counts[small_categories].sum()
plot_counts = category_counts[~small_categories]

if other_count > 0:
    plot_counts["Other"] = other_count

legend_labels = [
    f"{category} ({count})"
    for category, count in plot_counts.items()
]

plt.figure(figsize=(12, 8))

wedges, _, _ = plt.pie(
    plot_counts,
    labels=None,
    autopct=lambda pct: f"{pct:.1f}%" if pct >= MIN_PERCENT_LABEL else "",
    startangle=140,
    colors=plt.cm.tab10.colors,
    pctdistance=0.85,
    textprops={"fontsize": 18, "fontweight": "bold"},
)

plt.legend(
    wedges,
    legend_labels,
    loc="center left",
    bbox_to_anchor=(1, 0, 0.5, 1),
    fontsize=20,
)

plt.axis("equal")
plt.savefig(OUTPUT_IMAGE, dpi=300, bbox_inches="tight")

with open(OUTPUT_SUMMARY, "w", encoding="utf-8") as summary_file:
    summary_file.write(f"Total Junior members: {category_counts.sum()}\n\n")
    summary_file.write("Junior members by category:\n")

    for category, count in category_counts.items():
        summary_file.write(f"{category}: {count}\n")

plt.show()