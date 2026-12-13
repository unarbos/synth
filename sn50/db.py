import sqlite3

from sn50 import config as C

SCHEMA = """
CREATE TABLE IF NOT EXISTS miners(miner_id INTEGER PRIMARY KEY AUTOINCREMENT, uid INTEGER, coldkey TEXT,
  hotkey TEXT, source TEXT, first_seen TEXT, UNIQUE(uid, coldkey, hotkey));
CREATE TABLE IF NOT EXISTS prompts(competition TEXT, asset TEXT, start_time INTEGER, status TEXT,
  scored_time INTEGER, n_accepted INTEGER, trailing_median REAL, voided INTEGER DEFAULT 0, note TEXT,
  updated_at TEXT, PRIMARY KEY(competition, asset, start_time));
CREATE TABLE IF NOT EXISTS prompt_scores(competition TEXT, asset TEXT, start_time INTEGER, scored_time INTEGER,
  miner_id INTEGER, uid INTEGER, hotkey TEXT, source TEXT, total_crps REAL, crps_data TEXT, prompt_score_v3 REAL,
  percentile95 REAL, lowest_score REAL, score_capped INTEGER, format_validation TEXT, voided INTEGER,
  counted_sub TEXT, metagraph_block INTEGER);
CREATE INDEX IF NOT EXISTS ps_t ON prompt_scores(competition, scored_time);
CREATE TABLE IF NOT EXISTS prices(competition TEXT, asset TEXT, start_time INTEGER, grid_ts INTEGER, price REAL,
  source TEXT, symbol TEXT, fetched_at TEXT);
CREATE INDEX IF NOT EXISTS pr_t ON prices(fetched_at);
CREATE TABLE IF NOT EXISTS rewards(pass_time TEXT, competition_label TEXT, miner_id INTEGER, uid INTEGER,
  hotkey TEXT, smoothed_score REAL, reward_weight REAL);
CREATE INDEX IF NOT EXISTS rw_t ON rewards(pass_time);
CREATE TABLE IF NOT EXISTS weights(at TEXT, block INTEGER, epoch INTEGER, dry_run INTEGER, n_uids INTEGER,
  vector_json TEXT, uint_uids TEXT, uint_weights TEXT, note TEXT);
"""


def connect() -> sqlite3.Connection:
    C.DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(C.DB_PATH, timeout=60)
    con.execute("PRAGMA journal_mode=WAL")
    con.execute("PRAGMA synchronous=NORMAL")
    con.executescript(SCHEMA)
    return con
