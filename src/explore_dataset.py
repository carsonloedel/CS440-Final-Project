import sqlite3
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATABASE = PROJECT_ROOT / "data" / "raw" / "agent_skills_sample.db"

conn = sqlite3.connect(DATABASE)
cursor = conn.cursor()

# List all tables
cursor.execute(
    "SELECT name FROM sqlite_master WHERE type='table'"
)

print("DATABASE TABLES:")
for table in cursor.fetchall():
    print(table[0])

# Inspect the artifacts table
cursor.execute("PRAGMA table_info(artifacts)")

print("\nARTIFACTS TABLE COLUMNS:")
for column in cursor.fetchall():
    print(column[1], "-", column[2])

# Count skill occurrences
cursor.execute("SELECT COUNT(*) FROM artifacts")
print("\nTotal skill occurrences:", cursor.fetchone()[0])

# Count unique skill contents
cursor.execute(
    "SELECT COUNT(*) FROM artifacts WHERE dedup_primary = 1"
)
print("Unique skill contents:", cursor.fetchone()[0])

cursor.execute("""
    SELECT name, description, content
    FROM artifacts
    WHERE dedup_primary = 1
      AND content IS NOT NULL
    LIMIT 5
""")

print("\nSAMPLE SKILLS:")

for i, (name, description, content) in enumerate(
    cursor.fetchall(), start=1
):
    print(f"\n--- Skill {i} ---")
    print("Name:", name)
    print("Description:", description)
    print("Content Preview:", content[:500])

conn.close()