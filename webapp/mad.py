"""The MAD maintenance-action metadata DB and the category list shared with it.

* The metadata DB (one row per video: action `category`, `tool`, `device`, `component`, `hands`,
  `annotation_path`) is read from a local copy, refreshed when the file on the cluster changes. It is only
  read here; nothing is written back (that is the separate publish step).
* Categories come from the DB vocabulary, so the exported annotations.json and the DB use the same names.
  Ids are kept in `mad_categories.json` next to this file and never change once given out: names that show
  up later (a new DB value, or a name typed in the annotator) are appended with the next free id.
  "hands" keeps id 10 (supercategory TOOL), as in the existing annotations, because the MAD-PREPROCESS
  scripts find hands by that name; left/right goes into each annotation's `hand_side`.
"""
import collections
import json
import os
import shutil
import sqlite3
import threading
import time

from . import config, db

TABLE = 'MaintenanceActions_metadata'
CATS_FILE = os.environ.get('ANNOT_CATEGORIES_FILE',
                           os.path.join(os.path.dirname(os.path.abspath(__file__)), 'mad_categories.json'))
HANDS_ID = 10
KINDS = ('TOOL', 'DEVICE', 'COMPONENT')          # DB column -> supercategory
COLUMN = {'TOOL': 'tool', 'DEVICE': 'device', 'COMPONENT': 'component'}

_lock = threading.RLock()
_state = {'checked': 0.0, 'sig': None, 'rows': [], 'index': {}, 'actions': []}


def _clean(v):
    return '' if v is None else str(v).strip()


def key_of(rel):
    """Lookup key for a video path ('Attach/GX018810.MP4' or 'MaintenanceActionDataset/Attach/GX018810.MP4'):
    (parent folder, file stem), lower case. Same rule as MAD-PREPROCESS/dataset_utils/detseg_common.py."""
    parts = rel.replace('\\', '/').split('/')
    folder = parts[-2].lower() if len(parts) >= 2 else ''
    return folder, os.path.splitext(parts[-1])[0].lower()


# ---------------------------------------------------------------- metadata DB
def _load():
    """Refresh the local copy of the DB if the cluster file changed (checked at most once a minute)."""
    with _lock:
        now = time.time()
        if now - _state['checked'] < 60 and _state['sig'] is not None:
            return _state
        _state['checked'] = now
        src = config.MAD_DB
        local = os.path.join(config.DATA_DIR, 'mad_metadata.db')
        try:
            st = os.stat(src)
            sig = (st.st_size, int(st.st_mtime))
        except OSError:
            sig = None                                  # cluster not mounted: keep using the last copy
        if sig is not None and sig != _state['sig']:
            os.makedirs(config.DATA_DIR, exist_ok=True)
            try:
                shutil.copyfile(src, local + '.tmp')       # never open SQLite over the rclone mount
                os.replace(local + '.tmp', local)
            except OSError as e:
                # the mount can't serve it (e.g. its cache disk is full): keep the last copy, try again in a minute
                print(f'Could not copy the metadata DB from {src}: {e}. Using the last copy.')
                try:
                    os.remove(local + '.tmp')
                except OSError:
                    pass
                sig = None
        if not os.path.isfile(local):
            _state.update(sig=('none',), rows=[], index={}, actions=[])
            return _state
        if sig == _state['sig'] and _state['rows']:
            return _state
        _read_local(local, sig or ('local',))
        return _state


def _read_local(local, sig):
    with _lock:
        c = sqlite3.connect(local)
        c.row_factory = sqlite3.Row
        rows = [dict(r) for r in c.execute(f'SELECT * FROM {TABLE}')]
        c.close()
        index = {}
        for r in rows:
            if r.get('video_path'):
                index.setdefault(key_of(r['video_path']), r)
        actions = [a for a, _ in collections.Counter(_clean(r.get('category')) for r in rows).most_common() if a]
        _state.update(sig=sig, rows=rows, index=index, actions=actions, by_id={r['id']: r for r in rows})
        _sync_categories(rows)


def replace_local(path):
    """After a publish: use the DB just uploaded as the local copy (the mount may show the old file for a few
    minutes). The copy from the mount is taken again once the mount reports the new file."""
    with _lock:
        _load()
        local = os.path.join(config.DATA_DIR, 'mad_metadata.db')
        shutil.copyfile(path, local + '.tmp')
        os.replace(local + '.tmp', local)
        # keep the mount file's last signature: the mount's copy is taken again once it reports a change
        _read_local(local, _state['sig'])
        _state['checked'] = time.time()


def row_for(rel):
    """The metadata row of a video (by folder + stem), or None."""
    return _load()['index'].get(key_of(rel))


# Offered when there is no metadata DB (the MAD dataset's 20 action labels). Annotators can add their own.
DEFAULT_ACTIONS = ['Attach', 'Click', 'Close', 'Cut', 'Detach', 'Hammering', 'Lift', 'Measure', 'Open', 'Pick',
                   'Piping', 'Plug', 'Pull', 'Push', 'Put', 'Remove', 'Screw', 'Screw in', 'Screw out', 'Unplug']


def actions():
    """Clip action labels: those used in the DB `category` column, most common first (the defaults without a DB),
    then any other label already given to a video here."""
    out = list(_load()['actions']) or list(DEFAULT_ACTIONS)
    seen = {a.lower() for a in out}
    for r in db.all_("SELECT DISTINCT action FROM videos WHERE action IS NOT NULL AND action != '' ORDER BY action"):
        if r['action'].lower() not in seen:
            seen.add(r['action'].lower())
            out.append(r['action'])
    return out


def row_by_id(db_id):
    return _load().get('by_id', {}).get(db_id)


def annotated_rows():
    """Every DB row with an annotation_path (annotated with the old scheme, or published from here)."""
    return [r for r in _load()['rows'] if _clean(r.get('annotation_path'))]


def has_old_annotation(rel):
    r = row_for(rel)
    return bool(r and _clean(r.get('annotation_path')))


def summary(r):
    """The parts of a metadata row the annotator shows."""
    if not r:
        return None
    return {'id': r['id'], 'video_path': r['video_path'], 'action': _clean(r.get('category')),
            'tool': canonical('TOOL', r.get('tool')), 'device': canonical('DEVICE', r.get('device')),
            'component': canonical('COMPONENT', r.get('component')), 'hands': r.get('hands'),
            'annotation_path': _clean(r.get('annotation_path'))}


# ---------------------------------------------------------------- categories
def _read_cats():
    if os.path.isfile(CATS_FILE):
        with open(CATS_FILE, encoding='utf-8') as fh:
            return json.load(fh)['categories']
    return None


def _write_cats(cats):
    tmp = CATS_FILE + '.tmp'
    with open(tmp, 'w', encoding='utf-8') as fh:
        json.dump({'note': 'Category ids for annotations.json. Built from the maintenance_dataset.db vocabulary; '
                           'ids never change, new names are appended. "hands" stays id 10.',
                   'categories': cats}, fh, indent=1, ensure_ascii=False)
    os.replace(tmp, CATS_FILE)


def _sync_categories(rows):
    """Make sure every tool/device/component name in the DB has a category (first run: build the list)."""
    with _lock:
        cats = _read_cats()
        # the spelling used most often in the DB is the category name ("power cable" x350 beats "Power Cable" x6)
        freq = {k: collections.Counter(_clean(r.get(COLUMN[k])) for r in rows if _clean(r.get(COLUMN[k]))) for k in KINDS}
        names = {}
        for k in KINDS:
            best = {}
            for n, c in freq[k].most_common():
                best.setdefault(n.lower(), n)
            names[k] = list(best.values())             # most common first
        if cats is None:
            cats, nid = [{'id': HANDS_ID, 'name': 'hands', 'supercategory': 'TOOL'}], 0
            for k in KINDS:
                for n in names[k]:
                    if nid == HANDS_ID:
                        nid += 1
                    cats.append({'id': nid, 'name': n, 'supercategory': k})
                    nid += 1
            cats.sort(key=lambda c: c['id'])
            _write_cats(cats)
        else:
            have = {(c['supercategory'], c['name'].lower()) for c in cats}
            added = False
            for k in KINDS:
                for n in names[k]:
                    if (k, n.lower()) not in have:
                        cats.append({'id': max(c['id'] for c in cats) + 1, 'name': n, 'supercategory': k})
                        have.add((k, n.lower()))
                        added = True
            if added:
                _write_cats(cats)
        _cache['cats'] = cats


_cache = {'cats': None}


def categories():
    with _lock:
        if _cache['cats'] is None:
            _load()
            if _cache['cats'] is None:                  # no DB at all: start from hands only
                _cache['cats'] = _read_cats() or [{'id': HANDS_ID, 'name': 'hands', 'supercategory': 'TOOL'}]
        return _cache['cats']


def canonical(kind, name):
    """The category spelling for a name typed or found in the DB ('' if empty)."""
    name = _clean(name)
    if not name:
        return ''
    for c in categories():
        if c['supercategory'] == kind and c['name'].lower() == name.lower():
            return c['name']
    return name


def category_id(kind, name):
    """Category id for an object. Hands of any side -> 10. A new name is appended to the list."""
    if kind == 'HAND':
        return HANDS_ID
    name = _clean(name)
    with _lock:
        cats = categories()
        for c in cats:
            if c['supercategory'] == kind and c['name'].lower() == name.lower():
                return c['id']
        c = {'id': max(x['id'] for x in cats) + 1, 'name': name, 'supercategory': kind}
        cats.append(c)
        _write_cats(cats)
        return c['id']


def class_lists():
    """Names offered in the class picker per object kind (DB vocabulary, most common first)."""
    out = {k: [c['name'] for c in categories() if c['supercategory'] == k and c['name'] != 'hands'] for k in KINDS}
    out['HAND'] = ['left hand', 'right hand', 'hands']
    return out
