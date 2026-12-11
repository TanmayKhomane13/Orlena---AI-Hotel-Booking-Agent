import sqlite3
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

DB_PATH = BASE_DIR / "orlena.db"
SCHEMA_PATH = BASE_DIR / "schema.sql"

def get_connection():
    conn = sqlite3.connect(DB_PATH)
    conn.execute("PRAGMA foreign_keys = ON")

    return conn

def initialize_database():
    with get_connection() as conn:
        with open(SCHEMA_PATH, "r") as file:
            schema = file.read()

        conn.executescript(schema)

    print("Database initialized successfully!")

if __name__ == "__main__":
    initialize_database()
