"""Database layer: SQLite storage of agents, uploaded files (arranged by agent and variant) and evaluation results."""
import hashlib
import os
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone

VARIANTS = ("instructions", "decision_table", "hybrid")
KINDS = ("golden", "runs", "judge")

SCHEMA = """
CREATE TABLE IF NOT EXISTS agents(
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL UNIQUE,
    description TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS files(
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    agent_id INTEGER NOT NULL REFERENCES agents(id) ON DELETE CASCADE,
    kind TEXT NOT NULL CHECK(kind IN ('golden','runs','judge')),
    variant TEXT NOT NULL DEFAULT '',            -- '' for the golden dataset (shared by all variants)
    filename TEXT NOT NULL,
    sha256 TEXT NOT NULL,
    content BLOB NOT NULL,
    uploaded_at TEXT NOT NULL,
    UNIQUE(agent_id, kind, variant));
CREATE TABLE IF NOT EXISTS evaluations(
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    agent_id INTEGER NOT NULL REFERENCES agents(id) ON DELETE CASCADE,
    created_at TEXT NOT NULL,
    pipeline_version TEXT, checks_version TEXT,
    status TEXT NOT NULL,                         -- ok | empty | error
    message TEXT NOT NULL DEFAULT '',
    input_hashes TEXT, metrics_json TEXT, ranking_json TEXT, integrity_json TEXT,
    report_zip BLOB);
"""


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class Database:
    def __init__(self, path=None):
        self.path = path or os.environ.get("LUNA_EVAL_DB", "data/luna_eval.db")
        if self.path != ":memory:":
            os.makedirs(os.path.dirname(os.path.abspath(self.path)), exist_ok=True)
        self._mem = sqlite3.connect(":memory:") if self.path == ":memory:" else None
        with self.conn() as c:
            c.executescript(SCHEMA)

    @contextmanager
    def conn(self):
        c = self._mem or sqlite3.connect(self.path)
        c.row_factory = sqlite3.Row
        c.execute("PRAGMA foreign_keys = ON")
        try:
            yield c
            c.commit()
        finally:
            if not self._mem:
                c.close()

    # agents
    def upsert_agent(self, name, description=""):
        with self.conn() as c:
            row = c.execute("SELECT id FROM agents WHERE name=?", (name,)).fetchone()
            if row:
                c.execute("UPDATE agents SET description=? WHERE id=?", (description, row["id"]))
                return row["id"]
            return c.execute("INSERT INTO agents(name,description,created_at) VALUES(?,?,?)",
                             (name, description, now())).lastrowid

    def get_agent(self, agent_id):
        with self.conn() as c:
            r = c.execute("SELECT * FROM agents WHERE id=?", (agent_id,)).fetchone()
            return dict(r) if r else None

    def list_agents(self):
        with self.conn() as c:
            return [dict(r) for r in c.execute("SELECT * FROM agents ORDER BY created_at DESC, id DESC")]

    def delete_agent(self, agent_id):
        with self.conn() as c:
            c.execute("DELETE FROM agents WHERE id=?", (agent_id,))

    # files
    def save_file(self, agent_id, kind, variant, filename, data):
        if kind not in KINDS: raise ValueError(f"kind must be one of {KINDS}")
        if kind == "golden": variant = ""
        elif variant not in VARIANTS: raise ValueError(f"variant must be one of {VARIANTS}")
        with self.conn() as c:
            c.execute("INSERT OR REPLACE INTO files(agent_id,kind,variant,filename,sha256,content,uploaded_at) VALUES(?,?,?,?,?,?,?)",
                      (agent_id, kind, variant, filename, hashlib.sha256(data).hexdigest(), data, now()))

    def list_files(self, agent_id):
        with self.conn() as c:
            return [dict(r) for r in c.execute(
                "SELECT id,kind,variant,filename,sha256,length(content) AS bytes,uploaded_at FROM files WHERE agent_id=? ORDER BY kind,variant", (agent_id,))]

    def get_files(self, agent_id):
        with self.conn() as c:
            return [dict(r) for r in c.execute("SELECT * FROM files WHERE agent_id=? ORDER BY kind,variant", (agent_id,))]

    # evaluations
    def save_evaluation(self, agent_id, **f):
        cols = ["agent_id", "created_at"] + list(f)
        with self.conn() as c:
            return c.execute(f"INSERT INTO evaluations({','.join(cols)}) VALUES({','.join('?' * len(cols))})",
                             [agent_id, now()] + list(f.values())).lastrowid

    def list_evaluations(self, agent_id):
        with self.conn() as c:
            return [dict(r) for r in c.execute(
                "SELECT id,created_at,pipeline_version,status,message FROM evaluations WHERE agent_id=? ORDER BY id DESC", (agent_id,))]

    def get_evaluation(self, evaluation_id):
        with self.conn() as c:
            r = c.execute("SELECT * FROM evaluations WHERE id=?", (evaluation_id,)).fetchone()
            return dict(r) if r else None
