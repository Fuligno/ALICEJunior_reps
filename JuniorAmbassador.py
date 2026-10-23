import argparse
from pathlib import Path

import pandas as pd


def main():
    parser = argparse.ArgumentParser(
        description="List active members with Ambassador appointments."
    )
    parser.add_argument("csv_file", help="Path to the input CSV file")
    parser.add_argument(
        "-o",
        "--output",
        default="active_ambassadors.txt",
        help="Path to the output text file (default: active_ambassadors.txt)",
    )
    args = parser.parse_args()

    df = pd.read_csv(args.csv_file)
    df.columns = df.columns.str.strip()

    required_columns = {
        "Member", "Appointment", "Status", "Start Date", "End Date"
    }
    missing_columns = required_columns - set(df.columns)
    if missing_columns:
        parser.error(
            f"Missing required columns: {', '.join(sorted(missing_columns))}"
        )

    active = (
        df["Status"]
        .astype("string")
        .str.strip()
        .str.casefold()
        .eq("active")
        .fillna(False)
    )

    ambassador = (
        df["Appointment"]
        .astype("string")
        .str.contains(r"\bAmbassadors?\b", case=False, na=False)
    )

    result = (
        df.loc[
            active & ambassador,
            ["Member", "Appointment", "Start Date", "End Date"],
        ]
        .drop_duplicates()
        .sort_values(
            ["Appointment", "Member"],
            key=lambda column: column.str.casefold(),
        )
        .fillna("")
    )

    output_path = Path(args.output)

    with output_path.open("w", encoding="utf-8") as output:
        if result.empty:
            output.write("No active Ambassadors found.\n")
        else:
            for member, appointment, start_date, end_date in result.itertuples(
                index=False, name=None
            ):
                output.write(f"{member}\n")
                output.write(f"{appointment}\n")
                output.write(f"Start Date: {start_date}\n")
                output.write(f"End Date: {end_date}\n\n")

    print(f"Saved {len(result)} matching appointments to {output_path}")


if __name__ == "__main__":
    main()