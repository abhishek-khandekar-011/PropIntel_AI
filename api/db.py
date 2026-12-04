import os
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone

SCHEMA = """
CREATE TABLE IF NOT EXISTS listings (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  created_at TEXT NOT NULL,
  updated_at TEXT NOT NULL,
  status TEXT NOT NULL,          -- live | rejected | pending_review
  status_reason TEXT,
  locality TEXT NOT NULL,
  zone TEXT,
  project_name TEXT,
  bhk INTEGER NOT NULL,
  carpet_sqft REAL NOT NULL,
  floor INTEGER,
  total_floors INTEGER,
  asking_price REAL NOT NULL,
  listing_json TEXT NOT NULL,    -- full submitted details
  gate_json TEXT NOT NULL,       -- gate result at decision time
  model_version TEXT NOT NULL,
  token_hash TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_status ON listings(status, locality);
"""


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@contextmanager
def connect(path):
    con = sqlite3.connect(path)
    con.row_factory = sqlite3.Row
    try:
        yield con
        con.commit()
    except Exception:
        con.rollback()
        raise
    finally:
        con.close()


def init_db(path):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with connect(path) as con:
        con.executescript(SCHEMA)


def insert_listing(con, row):
    cur = con.execute(
        """INSERT INTO listings (created_at, updated_at, status, status_reason,
             locality, zone, project_name, bhk, carpet_sqft, floor, total_floors,
             asking_price, listing_json, gate_json, model_version, token_hash)
           VALUES (:created_at, :updated_at, :status, :status_reason, :locality,
             :zone, :project_name, :bhk, :carpet_sqft, :floor, :total_floors,
             :asking_price, :listing_json, :gate_json, :model_version, :token_hash)""",
        row)
    return cur.lastrowid


def get_listing(con, listing_id):
    return con.execute("SELECT * FROM listings WHERE id = ?", (listing_id,)).fetchone()


def find_duplicate(con, d, exclude_id=0):
    """Exact-match check. Needs a project name or floor, or it would flag too much."""
    if not (d.get("project_name") or d.get("floor") is not None):
        return None
    row = con.execute(
        """SELECT id FROM listings
           WHERE status IN ('live', 'pending_review') AND id != ?
             AND lower(locality) = lower(?) AND bhk = ? AND carpet_sqft = ?
             AND IFNULL(floor, -1) = IFNULL(?, -1)
             AND IFNULL(total_floors, -1) = IFNULL(?, -1)
             AND IFNULL(lower(project_name), '') = IFNULL(lower(?), '')
           LIMIT 1""",
        (exclude_id, d["locality"], d["bhk"], d["carpet_sqft"],
         d.get("floor"), d.get("total_floors"), d.get("project_name"))).fetchone()
    return row["id"] if row else None


def list_live(con, locality=None, zone=None, bhk=None, max_price=None,
              limit=20, offset=0):
    sql, args = "SELECT * FROM listings WHERE status = 'live'", []
    if locality:
        sql += " AND lower(locality) = lower(?)"
        args.append(locality)
    if zone:
        sql += " AND zone = ?"
        args.append(zone)
    if bhk is not None:
        sql += " AND bhk = ?"
        args.append(bhk)
    if max_price is not None:
        sql += " AND asking_price <= ?"
        args.append(max_price)
    sql += " ORDER BY id DESC LIMIT ? OFFSET ?"
    args += [limit, offset]
    return con.execute(sql, args).fetchall()


def update_decision(con, listing_id, status, reason, asking_price, gate_json,
                    model_version, ts):
    con.execute(
        """UPDATE listings SET status = ?, status_reason = ?, asking_price = ?,
             gate_json = ?, model_version = ?, updated_at = ? WHERE id = ?""",
        (status, reason, asking_price, gate_json, model_version, ts, listing_id))