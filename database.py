"""
database.py  -  SQLite Database for Donor Pre-Screening Data
=============================================================
Stores all donor pre-screening interview sessions locally in an SQLite database.
Schema is fully aligned with the official Blood Bank Donor Questionnaire.

Features:
  - Complete schema matching all donor pre-screening questions
  - Automatic column migration (upgrades existing tables without data loss)
  - Full JSON archiving in raw_answers column
  - Query, export, and search methods

Usage:
    from database import DonorDB

    db = DonorDB()
    db.save_session(session_id, timestamp, answers)
    sessions = db.get_all_sessions()
    db.close()
"""

import sqlite3
import json
import os
from datetime import datetime

DB_FILE = "donor_data.db"

# Master Schema Definition: maps database column -> human-readable label & question ID
SCHEMA_COLUMNS = {
    # System / Metadata
    "session_id":               {"type": "TEXT UNIQUE NOT NULL", "label": "Session ID"},
    "timestamp":                {"type": "TEXT NOT NULL",        "label": "Timestamp"},

    # Section 1: Demographics & Basic Info
    "name":                     {"type": "TEXT DEFAULT ''",      "label": "Full Name"},
    "age":                      {"type": "TEXT DEFAULT ''",      "label": "Age"},
    "gender":                   {"type": "TEXT DEFAULT ''",      "label": "Gender (Male/Female/Other)"},
    "weight":                   {"type": "TEXT DEFAULT ''",      "label": "Weight (kg)"},
    "last_meal_time":           {"type": "TEXT DEFAULT ''",      "label": "Time of Last Meal"},

    # Section 2: Prior Donation History
    "donated_previously":       {"type": "TEXT DEFAULT ''",      "label": "Donated Previously (Yes/No)"},
    "last_donation_date":       {"type": "TEXT DEFAULT ''",      "label": "When Last Donated"},
    "previous_discomfort":      {"type": "TEXT DEFAULT ''",      "label": "Past Donation Discomfort"},

    # Section 3: Current Health & Immediate Eligibility (Q01-Q05)
    "feel_well_today":          {"type": "TEXT DEFAULT ''",      "label": "Q01: Feeling Well Today"},
    "eaten_last_4h":            {"type": "TEXT DEFAULT ''",      "label": "Q02: Eaten in Last 4 Hours"},
    "slept_well":               {"type": "TEXT DEFAULT ''",      "label": "Q03: Slept Well Last Night"},
    "risk_infection":           {"type": "TEXT DEFAULT ''",      "label": "Q04: Risk of Infection (Hepatitis/Malaria/HIV)"},
    "heavy_work_today":         {"type": "TEXT DEFAULT ''",      "label": "Q05: Heavy Work/Driving/Heights Today"},

    # Section 4: Recent Symptoms & Exposures (Q06-Q07)
    "recent_symptoms_6m":       {"type": "TEXT DEFAULT ''",      "label": "Q06: Symptoms in Past 6 Months"},
    "recent_exposures_12m":     {"type": "TEXT DEFAULT ''",      "label": "Q07: Exposures (Tattoo/Rabies/Piercing/Needle)"},

    # Section 5: Medical Conditions (Q08)
    "major_diseases":           {"type": "TEXT DEFAULT ''",      "label": "Q08a: Major Diseases (Permanent Deferral)"},
    "recent_illness":           {"type": "TEXT DEFAULT ''",      "label": "Q08b: Recent Illnesses (Temporary Deferral)"},

    # Section 6: Family & Surgeries (Q09-Q10)
    "family_diseases":          {"type": "TEXT DEFAULT ''",      "label": "Q09: Family Disease History"},
    "surgery_transfusion_12m":  {"type": "TEXT DEFAULT ''",      "label": "Q10: Surgery or Blood Transfusion in 12m"},

    # Section 7: Medications & Habits (Q11-Q12)
    "medications":              {"type": "TEXT DEFAULT ''",      "label": "Q11: Current Medications & Vaccines"},
    "alcohol_24h":              {"type": "TEXT DEFAULT ''",      "label": "Q11: Alcohol in Last 24 Hours"},
    "high_risk_behavior":       {"type": "TEXT DEFAULT ''",      "label": "Q12: High-Risk Behavior / Exposure"},

    # Section 8: Female Specific & Verification (Q13-Q15)
    "female_specific":          {"type": "TEXT DEFAULT ''",      "label": "Q13: Female Specific (Pregnancy/Lactation/Periods)"},
    "result_notification":      {"type": "TEXT DEFAULT ''",      "label": "Q14: Test Result Notification Preference"},
    "truthfulness_consent":     {"type": "TEXT DEFAULT ''",      "label": "Q15: Truthful Declaration & Consent"},

    # Raw Payload Storage
    "raw_answers":              {"type": "TEXT DEFAULT '{}'",    "label": "Complete Answers (JSON)"}
}


class DonorDB:
    """SQLite database for donor pre-screening records."""

    def __init__(self, db_path=None):
        self.db_path = db_path or os.path.abspath(DB_FILE)
        self.conn = sqlite3.connect(self.db_path)
        self.conn.row_factory = sqlite3.Row
        self._create_or_migrate_tables()

    def _create_or_migrate_tables(self):
        """Create donors table if missing, or add any newly defined columns."""
        # 1. Base table creation
        col_defs = ["id INTEGER PRIMARY KEY AUTOINCREMENT"]
        for col, meta in SCHEMA_COLUMNS.items():
            col_defs.append(f"{col} {meta['type']}")

        create_sql = f"CREATE TABLE IF NOT EXISTS donors (\n  " + ",\n  ".join(col_defs) + "\n);"
        self.conn.execute(create_sql)
        self.conn.commit()

        # 2. Check for missing columns in existing table (Migration)
        cursor = self.conn.execute("PRAGMA table_info(donors);")
        existing_cols = {row["name"] for row in cursor.fetchall()}

        for col, meta in SCHEMA_COLUMNS.items():
            if col not in existing_cols:
                # Add default safely
                alter_sql = f"ALTER TABLE donors ADD COLUMN {col} TEXT DEFAULT '';"
                try:
                    self.conn.execute(alter_sql)
                except sqlite3.OperationalError:
                    pass
        self.conn.commit()

    def save_session(self, session_id: str, timestamp: str, answers: dict):
        """Save or update a donor session in the database."""
        # Get list of valid columns (excluding id)
        cols = ["session_id", "timestamp"]
        vals = [session_id, timestamp]

        # Map answers to defined schema columns
        for col in SCHEMA_COLUMNS.keys():
            if col in ("session_id", "timestamp", "raw_answers"):
                continue
            cols.append(col)
            # Support both direct key match or legacy key aliases
            val = answers.get(col, "")
            if not val and col == "recent_donation":
                val = answers.get("donated_previously", "")
            vals.append(str(val) if val is not None else "")

        # Raw JSON archive
        cols.append("raw_answers")
        vals.append(json.dumps(answers, ensure_ascii=False))

        placeholders = ", ".join(["?"] * len(cols))
        col_names = ", ".join(cols)

        sql = f"INSERT OR REPLACE INTO donors ({col_names}) VALUES ({placeholders})"
        self.conn.execute(sql, vals)
        self.conn.commit()

    def get_all_sessions(self):
        """Retrieve all donor sessions ordered by newest first."""
        cursor = self.conn.execute(
            "SELECT * FROM donors ORDER BY timestamp DESC"
        )
        return [dict(row) for row in cursor.fetchall()]

    def get_session(self, session_id: str):
        """Retrieve a specific session by ID."""
        cursor = self.conn.execute(
            "SELECT * FROM donors WHERE session_id = ?", (session_id,)
        )
        row = cursor.fetchone()
        return dict(row) if row else None

    def get_session_count(self):
        """Return total number of donor sessions."""
        cursor = self.conn.execute("SELECT COUNT(*) FROM donors")
        return cursor.fetchone()[0]

    def search_by_name(self, name: str):
        """Search donors by name (partial match)."""
        cursor = self.conn.execute(
            "SELECT * FROM donors WHERE name LIKE ? ORDER BY timestamp DESC",
            (f"%{name}%",)
        )
        return [dict(row) for row in cursor.fetchall()]

    def close(self):
        """Close the database connection."""
        self.conn.close()


if __name__ == "__main__":
    db = DonorDB()
    count = db.get_session_count()
    print(f"DonorDB initialized successfully.")
    print(f"Total donor sessions: {count}")
    print(f"Schema columns: {len(SCHEMA_COLUMNS)}")
    db.close()
