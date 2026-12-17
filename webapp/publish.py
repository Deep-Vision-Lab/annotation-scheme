"""Publish finished videos to the cluster: copy each export folder to MAD-DetectionSegmentation and register it
in maintenance_dataset.db (annotation_path, and the labels where the annotation says otherwise).

Everything goes through rclone directly, never through the rclone mount: a copy into the mount only lands in
rclone's local cache and is uploaded later in the background, and SQLite must not be opened over the mount.

Order, so a failure never leaves the DB pointing at files that are not there:
  1. plan: download the DB, list the cluster folders, check every video (nothing is written)
  2. copy each video folder (rclone sync into its own folder: verified by size and hash)
  3. DB: back up the downloaded DB on the cluster (maintenance_dataset.db.bak_<date>_<time>, as the
     MAD-PREPROCESS scripts do) and locally, apply the changes to a copy, check it, make sure nobody changed
     the DB on the cluster meanwhile, upload it (rclone writes to a temporary name and renames), download it
     again and compare.
"""
import hashlib
import json
import os
import shutil
import sqlite3
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor

from . import config, db, engine, mad

TABLE = mad.TABLE
EXECUTOR = ThreadPoolExecutor(max_workers=1)
LABELS = (('action', 'category'), ('tool', 'tool'), ('device', 'device'), ('component', 'component'))


class PublishError(RuntimeError):
    pass


# ---------------------------------------------------------------- rclone
def _rc(*args, timeout=600):
    p = subprocess.run([config.RCLONE, *args], capture_output=True, text=True, timeout=timeout,
                       creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
    if p.returncode:
        err = [l for l in p.stderr.splitlines() if 'NOTICE' not in l] or p.stderr.splitlines()
        raise PublishError(f'rclone {args[0]} failed: ' + ' | '.join(err[-3:]))
    return p.stdout


def enabled():
    """Publish is on only when a cluster folder is configured (ANNOT_PUBLISH_REMOTE)."""
    return bool(config.PUBLISH_REMOTE)


def remote(*parts):
    if not enabled():
        raise PublishError('Publishing is off: set ANNOT_PUBLISH_REMOTE (in annot.env) and restart the server.')
    return '/'.join([config.PUBLISH_REMOTE.rstrip('/\\')] + [p.strip('/') for p in parts])


def _stat(path):
    """(size, modtime) of a file on the cluster."""
    out = json.loads(_rc('lsjson', path, '--files-only') or '[]')
    if not out:
        raise PublishError(f'Not found on the cluster: {path}')
    return out[0]['Size'], out[0]['ModTime']


def _dirs(path):
    """Folder names in a cluster folder ([] if it does not exist yet)."""
    try:
        return [d.rstrip('/') for d in _rc('lsf', path, '--dirs-only').splitlines() if d.strip()]
    except PublishError as e:
        if 'directory not found' in str(e) or 'not found' in str(e).lower():
            return []
        raise


def _md5(path):
    h = hashlib.md5()
    with open(path, 'rb') as fh:
        for b in iter(lambda: fh.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


# ---------------------------------------------------------------- what is waiting
def pending():
    """Finished videos whose current export is not on the cluster yet (never published, or finished again).
    Google Drive videos are not among them: their annotations go back to Drive on Finish. None when Publish is off."""
    if not enabled():
        return []
    return [v for v in db.all_("SELECT * FROM videos WHERE status='done' AND (published IS NULL OR updated > published) "
                               "AND rejected IS NULL ORDER BY folder, name") if not engine.in_drive(v)]


def deletions():
    """Videos deleted in the annotator whose DB row or file is still on the cluster. None when Publish is off."""
    if not enabled():
        return []
    return db.all_('SELECT * FROM videos WHERE rejected IS NOT NULL AND reject_files IS NULL ORDER BY folder, name')


def _missing(e):
    s = str(e).lower()
    return 'not found' in s or "doesn't exist" in s or 'no such file' in s


def _work_dir():
    d = os.path.join(config.DATA_DIR, 'publish')
    os.makedirs(os.path.join(d, 'backups'), exist_ok=True)
    return d


def _label_changes(info, row):
    """DB columns to change so the DB says what the annotation says. A kind with several objects (or none) keeps
    the DB value: the DB holds one name per column."""
    out, notes = {}, []
    cur = lambda col: mad._clean(row.get(col))
    for key, col in LABELS:
        val = (info.get(key) or '').strip()
        names = [n.strip() for n in val.split(',') if n.strip()] if key != 'action' else ([val] if val else [])
        if len(names) == 1:
            if names[0].lower() != cur(col).lower():
                out[col] = names[0]
        elif len(names) > 1:
            notes.append(f'{key}: several annotated ({", ".join(names)}); DB keeps "{cur(col)}"')
    hands = info.get('hands') or 0
    if hands in (1, 2) and hands != row.get('hands'):
        out['hands'] = hands
    return out, notes


def plan(ids=None):
    """Check every waiting video against the cluster. Reads only. Returns the plan and the DB copy it used."""
    work = _work_dir()
    stamp = time.strftime('%Y%m%d_%H%M%S')
    db_remote = remote(config.PUBLISH_DB)
    sig = _stat(db_remote)
    local = os.path.join(work, f'remote_{stamp}.db')
    _rc('copyto', db_remote, local)
    c = sqlite3.connect(local)
    c.row_factory = sqlite3.Row
    rows = {r['id']: dict(r) for r in c.execute(f'SELECT * FROM {TABLE}')}
    c.close()
    listed = {}
    items = []
    for v in pending():
        if ids is not None and v['id'] not in ids:
            continue
        folder, sub, stem = engine.export_names(v)
        rel_dir = f'{config.PUBLISH_ANN_ROOT}/{folder}/{sub}'
        ann_path = f'{rel_dir}/annotations.json'
        src = os.path.join(config.EXPORT_DIR, 'MAD-DetectionSegmentation', folder, sub)
        it = {'id': v['id'], 'video': engine.video_rel(v), 'db_id': v['db_id'], 'target': rel_dir,
              'annotation_path': ann_path, 'src': src, 'ok': False, 'why': '', 'changes': {}, 'notes': [],
              'republish': v['published'] is not None, 'images': 0, 'vis': 0}
        items.append(it)
        try:
            with open(os.path.join(src, 'annotations.json')) as fh:
                data = json.load(fh)
        except (OSError, ValueError):
            it['why'] = 'no export on this PC (press Finish video again)'
            continue
        it['annotations'] = len(data.get('annotations', []))
        it['images'] = len(os.listdir(os.path.join(src, 'images'))) if os.path.isdir(os.path.join(src, 'images')) else 0
        it['vis'] = len(os.listdir(os.path.join(src, 'vis'))) if os.path.isdir(os.path.join(src, 'vis')) else 0
        row = rows.get(v['db_id'])
        if not v['db_id'] or not row:
            it['why'] = 'not in the metadata DB'
            continue
        if mad.key_of(row['video_path'] or '') != mad.key_of(engine.video_rel(v)):
            it['why'] = f'DB row {v["db_id"]} is {row["video_path"]}, not this video'
            continue
        if not it['annotations']:
            it['why'] = 'the export has no annotations'
            continue
        have = mad._clean(row.get('annotation_path'))
        if have and have != ann_path:
            it['why'] = f'the DB already has annotation_path {have}'
            continue
        if folder not in listed:
            listed[folder] = _dirs(remote(config.PUBLISH_ANN_ROOT, folder))
        same = [d for d in listed[folder] if (d.split('_', 1)[1] if '_' in d else d).lower() == stem.lower()]
        others = [d for d in same if d != sub]
        if others:
            it['why'] = f'the cluster already has {config.PUBLISH_ANN_ROOT}/{folder}/{others[0]} for this video'
            continue
        if sub in same and v['published_path'] != ann_path:
            it['why'] = f'{rel_dir} already exists on the cluster and was not published from here'
            continue
        it['changes'], it['notes'] = _label_changes(data.get('info') or {}, row)
        if v.get('imported') and (v['published'] or 0) <= v['imported'] and sub in same:
            # the first publish of a corrected old annotation replaces a folder made outside this annotator
            it['backup'] = f'{config.PUBLISH_BACKUP_ROOT}/{folder}/{sub}_{stamp}'
            it['notes'].append(f'replaces the earlier annotation; its folder is first copied to {it["backup"]}')
        it['db_before'] = {col: row.get(col) for col in ('category', 'tool', 'device', 'component', 'hands')}
        it['ok'] = True
    dels = []
    for v in deletions():
        if ids is not None and v['id'] not in ids:
            continue
        rel = engine.video_rel(v)
        it = {'id': v['id'], 'kind': 'delete', 'video': rel, 'db_id': v['db_id'], 'reason': v['reject_reason'] or '',
              'ok': False, 'why': '', 'db_done': v['reject_db'] is not None, 'ann_dir': None, 'ann_backup': None,
              'file': f'{os.path.basename(config.MAD_DATASET)}/{rel}'}
        dels.append(it)
        row = rows.get(v['db_id']) if v['db_id'] else None
        if row and not it['db_done']:
            if mad.key_of(row['video_path'] or '') != mad.key_of(rel):
                it['why'] = f'DB row {v["db_id"]} is {row["video_path"]}, not this video'
                continue
            it['file'] = row['video_path'].replace('\\', '/').strip('/')
            ann = mad._clean(row.get('annotation_path')).replace('\\', '/').strip('/')
            if ann:
                it['ann_dir'] = ann.rsplit('/', 1)[0] if ann.lower().endswith('.json') else ann
                parts = it['ann_dir'].split('/')
                it['ann_backup'] = f'{config.PUBLISH_BACKUP_ROOT}/{"/".join(parts[1:-1] or ["Unsorted"])}/{parts[-1]}_deleted_{stamp}'
        elif not row:
            it['db_done'] = True                     # no row (any more): only the file is left to delete
        if it['db_done']:
            # a retry after the row was removed: the paths were noted when it was
            ev = db.one("SELECT data FROM events WHERE video_id=? AND kind='delete_db' ORDER BY id DESC LIMIT 1", v['id'])
            if ev:
                d = json.loads(ev['data'])
                it.update({k: d[k] for k in ('file', 'ann_dir', 'ann_backup') if d.get(k)})
        it['ok'] = True
    return {'items': items, 'deletions': dels, 'db': {'path': db_remote, 'size': sig[0], 'modtime': sig[1]}, 'db_copy': local,
            'remote': config.PUBLISH_REMOTE, 'stamp': stamp}


def preview():
    p = plan()
    os.remove(p.pop('db_copy'))
    for it in p['items']:
        it.pop('src', None)
    return p


def _delete_files(it):
    """After the DB no longer has the row: the video file is deleted from the cluster, and an annotation folder
    the row pointed to is moved to the backup folder (not deleted). Gone already counts as done."""
    if it.get('ann_dir'):
        try:
            _rc('moveto', remote(it['ann_dir']), remote(it['ann_backup']), timeout=1800)
        except PublishError as e:
            if not _missing(e):
                raise
            it['ann_backup'] = None
    try:
        _rc('deletefile', remote(it['file']))
    except PublishError as e:
        if not _missing(e):
            raise


# ---------------------------------------------------------------- publish
def run(job, ids, update_labels=True):
    job['phase'] = 'Checking the cluster'
    p = plan(set(ids))
    todo = [it for it in p['items'] if it['ok']]
    dels = [it for it in p['deletions'] if it['ok']]
    skipped = [{'video': it['video'], 'why': it['why']} for it in p['items'] + p['deletions'] if not it['ok']]
    job['total'], job['done'] = len(todo) + len(dels) + 1, 0
    copied, failed = [], []
    for it in todo:                                  # 1) the folders
        job['phase'] = f'Copying {it["video"]}'
        try:
            if it.get('backup'):
                job['phase'] = f'Backing up the earlier annotation of {it["video"]}'
                _rc('copy', remote(it['target']), remote(it['backup']), '--transfers', '16', '--checkers', '16', timeout=1800)
                job['phase'] = f'Copying {it["video"]}'
            # sync: the cluster folder becomes exactly the local one (a re-publish drops a vis/ no longer wanted)
            _rc('sync', it['src'], remote(it['target']), '--transfers', '16', '--checkers', '16', timeout=1800)
            # the folder on the cluster is ours from now on, so a retry after a failed DB step may replace it
            db.conn().execute('UPDATE videos SET published_path=? WHERE id=?', (it['annotation_path'], it['id']))
            copied.append(it)
        except Exception as e:
            failed.append({'video': it['video'], 'why': f'copy failed: {e}'})
        job['done'] += 1
    drop = [it for it in dels if not it['db_done']]           # rows to remove from the DB
    if not copied and not drop:
        os.remove(p['db_copy'])
        deleted = _finish_deletions(job, dels, failed)
        return {'published': [], 'deleted': deleted, 'skipped': skipped, 'failed': failed, 'backup': None}

    # 2) the DB
    job['phase'] = 'Updating the metadata DB'
    work = _work_dir()
    orig = p['db_copy']
    local_backup = os.path.join(work, 'backups', f'maintenance_dataset.db.bak_{p["stamp"]}')
    shutil.copyfile(orig, local_backup)
    new = os.path.join(work, f'new_{p["stamp"]}.db')
    shutil.copyfile(orig, new)
    c = sqlite3.connect(new)
    try:
        with c:
            for it in copied:
                sets = {'annotation_path': it['annotation_path']}
                if update_labels:
                    sets.update(it['changes'])
                c.execute(f'UPDATE {TABLE} SET ' + ', '.join(f'{k}=?' for k in sets) + ' WHERE id=?',
                          (*sets.values(), it['db_id']))
            for it in drop:
                c.execute(f'DELETE FROM {TABLE} WHERE id=?', (it['db_id'],))
        if c.execute('PRAGMA integrity_check').fetchone()[0] != 'ok':
            raise PublishError('the updated DB failed SQLite integrity_check; nothing was uploaded')
    finally:
        c.close()
    db_remote = p['db']['path']
    if _stat(db_remote) != (p['db']['size'], p['db']['modtime']):
        raise PublishError('maintenance_dataset.db changed on the cluster while publishing; the DB was not updated. '
                           'The folders were copied: press Publish again to register them.')
    backup_remote = f'{db_remote}.bak_{p["stamp"]}'
    _rc('copyto', orig, backup_remote)
    _rc('copyto', new, db_remote)
    check = os.path.join(work, f'check_{p["stamp"]}.db')
    _rc('copyto', db_remote, check)
    if _md5(check) != _md5(new):
        raise PublishError(f'the DB on the cluster does not match what was uploaded. The backup is {backup_remote} '
                           f'(and {local_backup} on this PC).')
    os.remove(check)

    now = time.time()
    for it in copied:
        db.conn().execute('UPDATE videos SET published=?, published_path=? WHERE id=?', (now, it['annotation_path'], it['id']))
        db.event(it['id'], 'publish', target=it['target'], db_id=it['db_id'],
                 changes=it['changes'] if update_labels else {}, backup=backup_remote, folder_backup=it.get('backup'))
    for it in drop:
        db.conn().execute('UPDATE videos SET reject_db=? WHERE id=?', (now, it['id']))
        db.event(it['id'], 'delete_db', db_id=it['db_id'], file=it['file'], ann_dir=it['ann_dir'],
                 ann_backup=it['ann_backup'], reason=it['reason'], backup=backup_remote)
    mad.replace_local(new)                           # the annotator sees the new annotation_path values at once
    os.remove(orig)
    deleted = _finish_deletions(job, dels, failed)   # 3) files of deleted videos, now that the DB has no row for them
    job['done'] = job['total']
    return {'published': [{'video': it['video'], 'target': it['target'], 'changes': it['changes'] if update_labels else {}}
                          for it in copied], 'deleted': deleted,
            'skipped': skipped, 'failed': failed, 'backup': backup_remote, 'local_backup': local_backup}


def _finish_deletions(job, dels, failed):
    out = []
    for it in dels:
        job['phase'] = f'Deleting {it["video"]}'
        try:
            _delete_files(it)
        except Exception as e:
            failed.append({'video': it['video'], 'why': f'its DB row is removed, but deleting the file failed: {e} '
                                                        f'(Publish tries again)'})
            continue
        db.conn().execute('UPDATE videos SET reject_files=? WHERE id=?', (time.time(), it['id']))
        db.event(it['id'], 'delete_files', file=it['file'], ann_backup=it['ann_backup'])
        shutil.rmtree(engine.frames_dir(it['id']), ignore_errors=True)       # its frames on this PC
        out.append({'video': it['video'], 'reason': it['reason'], 'file': it['file'], 'ann_backup': it['ann_backup']})
        job['done'] += 1
    return out
