"""SQLite store. Every action is written when it happens (nothing waits for the app to exit)."""
import json
import os
import sqlite3
import threading
import time

from . import config

SCHEMA = """
CREATE TABLE IF NOT EXISTS videos(
  id INTEGER PRIMARY KEY, key TEXT UNIQUE, folder TEXT, name TEXT,
  src_w INT, src_h INT, fps REAL, frames INT, work_w INT, work_h INT,
  status TEXT DEFAULT 'new', created REAL, updated REAL);
CREATE TABLE IF NOT EXISTS objects(
  video_id INT, id INT, cls TEXT, name TEXT, color TEXT, hidden INT DEFAULT 0,
  dirty_from INT, deleted INT DEFAULT 0, created REAL, PRIMARY KEY(video_id, id));
CREATE TABLE IF NOT EXISTS prompts(
  video_id INT, obj_id INT, frame INT, points TEXT, labels TEXT, box TEXT, updated REAL,
  PRIMARY KEY(video_id, obj_id, frame));
CREATE TABLE IF NOT EXISTS masks(
  video_id INT, obj_id INT, frame INT, score REAL, area INT, bbox TEXT, polys TEXT, rle TEXT,
  flags TEXT, iou_prev REAL, src TEXT, PRIMARY KEY(video_id, obj_id, frame));
CREATE TABLE IF NOT EXISTS reviews(video_id INT, frame INT, t REAL, PRIMARY KEY(video_id, frame));
CREATE TABLE IF NOT EXISTS dismissals(video_id INT, obj_id INT, frame INT, PRIMARY KEY(video_id, obj_id, frame));
CREATE TABLE IF NOT EXISTS snapshots(job_id TEXT, obj_id INT, frame INT, row TEXT, PRIMARY KEY(job_id, obj_id, frame));
CREATE TABLE IF NOT EXISTS jobs(id TEXT PRIMARY KEY, video_id INT, kind TEXT, state TEXT, result TEXT, created REAL);
CREATE TABLE IF NOT EXISTS custom_categories(id INTEGER PRIMARY KEY, name TEXT, supercategory TEXT, UNIQUE(name, supercategory));
CREATE TABLE IF NOT EXISTS events(id INTEGER PRIMARY KEY AUTOINCREMENT, video_id INT, t REAL, kind TEXT, data TEXT);
CREATE TABLE IF NOT EXISTS settings(key TEXT PRIMARY KEY, value TEXT);
"""

_local = threading.local()


def conn():
    c = getattr(_local, 'c', None)
    if c is None:
        os.makedirs(config.DATA_DIR, exist_ok=True)
        c = sqlite3.connect(config.DB_PATH, timeout=30, isolation_level=None)
        c.row_factory = sqlite3.Row
        c.execute('PRAGMA journal_mode=WAL')
        c.execute('PRAGMA synchronous=NORMAL')
        _local.c = c
    return c


def init():
    c = conn()
    c.executescript(SCHEMA)
    # v1 stored video keys relative to demo_data; keys are now absolute paths (the folder can change).
    for r in c.execute('SELECT id, key FROM videos').fetchall():
        if not os.path.isabs(r['key']):
            c.execute('UPDATE videos SET key=? WHERE id=?', (norm(os.path.join(config.DEMO_VIDEO_ROOT, r['key'])), r['id']))
    # v3: the video's metadata-DB row id, its clip action label, and whether its objects were pre-filled.
    have = {r[1] for r in c.execute('PRAGMA table_info(videos)')}
    # v4: when the video's export was published to the cluster (and the annotation_path written there).
    # v5: when a finished video was last changed (reviewed and corrected); Finish clears it.
    # v6: when an annotation already in the metadata DB was loaded in as masks (annotations.json from the cluster)
    # v7: deleted videos (corrupted, not egocentric): when and why; when Publish removed the DB row, and the file
    # v8: Google Drive videos: the `updated` time of the export last uploaded to Drive, and the last upload error
    # v9: workflow segments (segments.py): the sheet row as read at first open (JSON), the Drive path the export was
    # last uploaded to, and when a new range in the sheet replaced this cut
    for col, typ in (('db_id', 'INT'), ('action', 'TEXT'), ('prefilled', 'INT DEFAULT 0'),
                     ('published', 'REAL'), ('published_path', 'TEXT'), ('edited', 'REAL'), ('imported', 'REAL'),
                     ('rejected', 'REAL'), ('reject_reason', 'TEXT'), ('reject_db', 'REAL'), ('reject_files', 'REAL'),
                     ('drive_up', 'REAL'), ('drive_err', 'TEXT'),
                     ('segment', 'TEXT'), ('drive_dest', 'TEXT'), ('superseded', 'REAL')):
        if col not in have:
            c.execute(f'ALTER TABLE videos ADD COLUMN {col} {typ}')
    # v10: the segmentation model of the video, 'sam2' or 'sam3' (config.SEG_MODELS), set when it is first opened.
    # Videos with clicks or masks from before were segmented with SAM2.1.
    if 'seg_model' not in have:
        c.execute('ALTER TABLE videos ADD COLUMN seg_model TEXT')
        c.execute("UPDATE videos SET seg_model='sam2' WHERE id IN (SELECT video_id FROM prompts UNION "
                  "SELECT video_id FROM masks WHERE src IN ('click', 'prop'))")
    # v6: the mask a first click on a loaded-in mask refines (SAM2 gets it before the clicks), as RLE
    if 'seed' not in {r[1] for r in c.execute('PRAGMA table_info(prompts)')}:
        c.execute('ALTER TABLE prompts ADD COLUMN seed TEXT')


def norm(path):
    # abspath, not realpath: no filesystem calls, so keys of the 8000 videos on the rclone mount are cheap
    return os.path.normcase(os.path.abspath(path))


def setting(key, default=None):
    r = conn().execute('SELECT value FROM settings WHERE key=?', (key,)).fetchone()
    return r[0] if r else default


def set_setting(key, value):
    conn().execute('INSERT OR REPLACE INTO settings VALUES(?,?)', (key, value))


class tx:
    """with tx() as c: ... -- one transaction."""
    def __enter__(self):
        self.c = conn()
        self.c.execute('BEGIN IMMEDIATE')
        return self.c

    def __exit__(self, et, ev, tb):
        self.c.execute('COMMIT' if et is None else 'ROLLBACK')


def one(sql, *a):
    r = conn().execute(sql, a).fetchone()
    return dict(r) if r else None


def all_(sql, *a):
    return [dict(r) for r in conn().execute(sql, a).fetchall()]


def event(video_id, kind, **data):
    conn().execute('INSERT INTO events(video_id, t, kind, data) VALUES(?,?,?,?)',
                   (video_id, time.time(), kind, json.dumps(data)))


# ---------------------------------------------------------------- masks
def mask_row_to_entry(r):
    """Compact per-frame record sent to the browser: [score, area, bbox, polys, flags]."""
    return [r['score'], r['area'], json.loads(r['bbox']) if r['bbox'] else None,
            json.loads(r['polys']), json.loads(r['flags'] or '[]')]


def put_mask(c, video_id, obj_id, frame, d, src, flags=None, iou_prev=None):
    c.execute('INSERT OR REPLACE INTO masks VALUES(?,?,?,?,?,?,?,?,?,?,?)',
              (video_id, obj_id, frame, d['score'], d['area'], json.dumps(d['bbox']) if d['bbox'] else None,
               json.dumps(d['polys']), json.dumps(d['rle']), json.dumps(flags or []), iou_prev, src))
