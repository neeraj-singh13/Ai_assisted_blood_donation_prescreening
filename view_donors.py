"""
view_donors.py  -  View & Export Saved Donor Pre-Screening Records
===================================================================
Inspect donor records saved in the SQLite database (donor_data.db).

Usage:
    python view_donors.py               # View all records in a formatted table
    python view_donors.py --export      # Export all records to donors_export.csv
    python view_donors.py --search Name # Search for records by donor name
"""

import sys
import csv
import argparse
from database import DonorDB


def print_table(records):
    if not records:
        print("\n  [No donor records found in database.]\n")
        return

    print(f"\n{'=' * 90}")
    print(f"{'ID':<4} {'Date & Time':<20} {'Name':<22} {'Age':<8} {'Weight':<10} {'Donated 3m?':<12} {'Medication':<14}")
    print(f"{'=' * 90}")

    for r in records:
        # format timestamp nicely
        ts = r['timestamp'].replace('T', ' ')[:19]
        name = (r['name'] or '—')[:20]
        age = (r['age'] or '—')[:7]
        weight = (r['weight'] or '—')[:9]
        donation = (r['recent_donation'] or '—')[:11]
        meds = (r['medication'] or '—')[:13]
        print(f"{r['id']:<4} {ts:<20} {name:<22} {age:<8} {weight:<10} {donation:<12} {meds:<14}")

    print(f"{'=' * 90}")
    print(f"Total Records: {len(records)}\n")


def export_csv(records, filename="donors_export.csv"):
    if not records:
        print("No records to export.")
        return

    # Dynamically extract all available keys from the database records
    keys = list(records[0].keys())
    with open(filename, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        for r in records:
            writer.writerow({k: r.get(k, "") for k in keys})
    print(f"\n  ✅ Successfully exported {len(records)} records with all questionnaire fields to '{filename}'!\n")


def print_donor_detail(record):
    """Print complete 25-question breakdown for a single donor session."""
    if not record:
        print("\n  [Record not found.]\n")
        return

    ts = record.get('timestamp', '').replace('T', ' ')[:19]
    print(f"\n{'=' * 75}")
    print(f"  DONOR PRE-SCREENING FULL RECORD — ID #{record.get('id', '')}")
    print(f"  Session   : {record.get('session_id', '')}")
    print(f"  Timestamp : {ts}")
    print(f"{'=' * 75}")

    for k, v in record.items():
        if k in ('id', 'session_id', 'timestamp', 'raw_answers'):
            continue
        val = str(v).strip() if v else "—"
        label = k.replace('_', ' ').title()
        print(f"  {label:<32} : {val}")

    print(f"{'=' * 75}\n")


def main():
    parser = argparse.ArgumentParser(description="View or export donor pre-screening records.")
    parser.add_argument("--search", type=str, help="Search records by donor name")
    parser.add_argument("--detail", type=int, help="Show full answers for a specific donor ID")
    parser.add_argument("--export", action="store_true", help="Export all records to CSV file")
    args = parser.parse_args()

    db = DonorDB()

    if args.detail:
        cursor = db.conn.execute("SELECT * FROM donors WHERE id = ?", (args.detail,))
        row = cursor.fetchone()
        print_donor_detail(dict(row) if row else None)
    elif args.search:
        results = db.search_by_name(args.search)
        print(f"\nSearch results for '{args.search}':")
        print_table(results)
    elif args.export:
        records = db.get_all_sessions()
        export_csv(records)
    else:
        records = db.get_all_sessions()
        print_table(records)

    db.close()


if __name__ == "__main__":
    main()
