"""SAM2.1 / SAM 3 sessions, frame extraction, propagation, review flags and COCO export.

Each video is segmented with one model, chosen on the home page when it is first opened (seg_model). Each model's
video predictor is loaded once, when first needed. Each open video has one inference state, kept for the whole
session (least recently used states are dropped beyond config.MAX_SESSIONS and rebuilt from the
prompts in the database when the video is opened again). All GPU work holds one lock.
"""
import contextlib
import contextvars
import json
import os
import re
import shutil
import sys
import threading
import time
import traceback
import uuid
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

from . import config, db, drive, mad, segments
from .masks import describe, frame_flags, group_issues, iou, rle_decode, rle_encode


# ================================================================ videos on disk
# Each browser has its own video folder (an annotator's Google Drive folder, say): the server sets it per request
# from the browser's cookie. Without one, the folder last chosen on the server PC itself (settings table).
ROOT = contextvars.ContextVar('video_root', default=None)


def default_root():
    return db.setting('video_root') or config.VIDEO_ROOT


def video_root():
    return ROOT.get() or default_root()


def in_context(fn):
    """fn, to run in another thread with this request's video folder."""
    ctx = contextvars.copy_context()
    return lambda *a, **k: ctx.run(fn, *a, **k)


def natural_key(rel):
    """Sort like Windows Explorer: case-insensitive, numbers compared as numbers (GX018604 < GX0186031)."""
    return [(0, int(t), t) if t.isdigit() else (1, 0, t) for t in re.split(r'(\d+)', rel.lower()) if t]


_FILES = {}                 # root -> (time listed, [rel paths]); listing 8000 files over rclone takes seconds
_FILES_TTL = 60


def list_video_files(root=None, fresh=False):
    """Videos under the folder as paths relative to it ('Cut/GX018603.MP4'), in annotation order:
    folder by folder, then file name, both in Explorer order. Cached for a minute."""
    root = root or video_root()
    src = drive.for_root(root)
    if src:                 # a Google Drive folder: the clips of its workflow videos' segments (from the sheet)
        drive.files(root)                 # relists the folder in the background when the list is old
        return segments.listing(drive.for_root(root))
    hit = _FILES.get(root)
    if hit and not fresh and time.time() - hit[0] < _FILES_TTL:
        return hit[1]
    out = []
    root_depth = os.path.abspath(root).rstrip(os.sep).count(os.sep)
    for dp, dirs, fs in os.walk(root):
        # videos sit in <root>/<Folder>/<video> (or directly in root); deeper folders hold derived data
        # (Flow/, poses/, 3D_Poses_DynHaMeR/ with thousands of files and visualisation .mp4s), never walked
        depth = os.path.abspath(dp).rstrip(os.sep).count(os.sep) - root_depth
        dirs[:] = [d for d in dirs if not d.startswith('.')] if depth < config.VIDEO_DEPTH - 1 else []
        for f in fs:
            if f.lower().endswith(config.VIDEO_EXTS) and not f.startswith('.'):
                out.append(os.path.relpath(os.path.join(dp, f), root).replace(os.sep, '/'))
    if config.ONLY_DB_VIDEOS and db.norm(root) == db.norm(config.MAD_DATASET) and mad._load()['rows']:
        out = [r for r in out if mad.row_for(r)]
    out.sort(key=lambda r: [natural_key(p) for p in r.split('/')])
    _FILES[root] = (time.time(), out)
    return out


def video_key(rel, root=None):
    """Database key of a video in the folder (no filesystem access)."""
    return db.norm(os.path.join(root or video_root(), rel))


def video_rows_by_key():
    """Every opened video with how much work it holds, keyed by video_key (one query)."""
    return {r['key']: r for r in db.all_(
        'SELECT v.*, (SELECT COUNT(*) FROM reviews r WHERE r.video_id=v.id) AS accepted, '
        '(SELECT COUNT(*) FROM objects o WHERE o.video_id=v.id AND o.deleted=0) AS objects FROM videos v')}


def mad_row(rel, root=None):
    """The metadata-DB row of a video in the folder, or None. Videos from Google Drive have none: they are not in
    the dataset, even when a folder and file name happen to match one."""
    return None if drive.for_root(root or video_root()) else mad.row_for(rel)


def is_annotated(rel, row):
    """Already annotated: finished here, or the metadata DB has an annotation_path for it."""
    if bool(row and row['status'] in ('done', 'saving')):
        return True
    m = mad_row(rel)
    return bool(m and mad._clean(m.get('annotation_path')))


def is_todo(rel, row):
    """Whether Continue / Next video should stop at this video. Annotated and deleted videos never come up again."""
    return (not (config.HIDE_ANNOTATED and is_annotated(rel, row)) and not (row and row['status'] in ('done', 'saving'))
            and not (row and (row.get('rejected') or row.get('superseded'))))


def in_dataset(v):
    """Whether a video is in the MAD dataset on the cluster (a deleted one is then removed there by Publish)."""
    return db.norm(v['key']).startswith(db.norm(config.MAD_DATASET) + os.sep)


def in_drive(v):
    """Whether a video comes from a Google Drive folder (its annotation goes back there, not to the cluster)."""
    return drive.for_key(v['key'])[0] is not None


# ---------------------------------------------------------------- Google Drive videos: downloaded when needed
_DOWNLOADS = {}                                   # local path -> download or prepare job
_DL_LOCK = threading.Lock()
_DL_EXEC = ThreadPoolExecutor(max_workers=2)
_PREP_EXEC = ThreadPoolExecutor(max_workers=2)    # segments: wait for their workflow video's download, then cut
_UP_EXEC = ThreadPoolExecutor(max_workers=1)      # uploads of finished annotations, one at a time


def segment_of(rel, root=None):
    """(the sheet row, workflow video path) of a segment clip in a Drive folder, or (None, None) when there is none
    or the row now has another range (then this clip is not that row's segment any more)."""
    src = drive.for_root(root or video_root())
    seg, wrel = segments.for_rel(src, rel) if src else (None, None)
    if seg is None or seg['problem'] or segments.seg_rel(seg, wrel).lower() != rel.lower():
        return None, None
    return seg, wrel


def segment_now(v):
    """(row, workflow path) of a segment video for saving it: the sheet's current row, or the stored one when the row
    is gone or has another range (the clip and frames are the stored range's). (None, None) for other videos."""
    if not v['segment']:
        return None, None
    stored = json.loads(v['segment'])
    seg, wrel = segment_of(video_rel(v))
    return (seg, wrel) if seg else (stored, stored.get('workflow_rel'))


def segment_info(v):
    """What the page shows about a segment video: its sheet row (the current one, or as stored when the row is gone
    or its range changed), whether that row is still in the sheet, and where its masked objects differ from the row;
    None for other videos."""
    if not v['segment']:
        return None
    seg, _ = segment_of(video_rel(v))
    stored = json.loads(v['segment'])
    if seg is None:
        moved = v['superseded'] is not None
        return {'row': stored, 'in_sheet': False, 'notes': [
            "The sheet changed this segment's range: this clip is kept as it was and can't be finished; annotate the "
            "new range from the list" if moved else 'This segment is no longer in the sheet']}
    return {'row': dict(seg, workflow_rel=stored.get('workflow_rel')), 'in_sheet': True, 'notes': segments.notes(v, seg)}


def needs_prepare(rel, root=None):
    """A segment of a Drive folder whose clip is not cut (or was removed): it is needed for the frames and, on
    Finish, is saved with the annotation."""
    root = root or video_root()
    return bool(drive.for_root(root)) and not os.path.isfile(os.path.join(root, *rel.split('/')))


def prepare_job(rel, root=None):
    """The job making a segment's clip: its workflow video is downloaded (one download shared by all its segments),
    then the segment is cut. One job per clip, shared by Open and the fetch-ahead; None if the clip exists."""
    root = root or video_root()
    src = drive.for_root(root)
    p = os.path.join(root, *rel.split('/'))
    if not src or os.path.isfile(p):
        return None
    seg, wrel = segments.for_rel(src, rel)
    if seg is None or segments.seg_rel(seg, wrel) != rel:
        raise FileNotFoundError(rel)          # the row is gone, or its range changed (a new clip)
    with _DL_LOCK:
        j = _DOWNLOADS.get(p)
        if j and j['state'] in ('queued', 'running'):
            return j
        j = start_job('prepare', 0, _prepare, src, root, rel, seg, wrel, executor=_PREP_EXEC, dedup=False)
        j['key'] = rel
        _DOWNLOADS[p] = j
        return j


def _prepare(job, src, root, rel, seg, wrel):
    if not drive.here(src, wrel):
        d = download_job(wrel, root)
        while d is not None and d['state'] in ('queued', 'running'):
            job['phase'] = 'Waiting to download' if d['state'] == 'queued' else 'Downloading from Google Drive'
            job['done'], job['total'] = d['done'], d['total']
            time.sleep(0.3)
        if d is not None and d['state'] != 'done':
            raise RuntimeError(d['error'] or 'The download from Google Drive failed')
    out = os.path.join(root, *rel.split('/'))
    r = segments.cut(job, drive.local_path(src, wrel), seg['start_f'], seg['end_f'], seg['fps'], out)
    if r['short']:                  # no clip was written; the row is listed as a problem from now on
        why = (f"The sheet's End ({seg['end_s']} s) is after the end of {wrel} (only {r['frames']} frames from its "
               f"Start): fix the row in the sheet")
        segments.mark_short(src, rel, why)
        raise RuntimeError(why)
    return {'path': out, 'frames': r['frames']}


def download_job(rel, root=None):
    """The job downloading a Drive video (one per video, shared by all its segments), or None if it is already on
    this PC."""
    root = root or video_root()
    src = drive.for_root(root)
    if not src or drive.here(src, rel):
        return None
    p = drive.local_path(src, rel)
    with _DL_LOCK:
        j = _DOWNLOADS.get(p)
        if j and j['state'] in ('queued', 'running'):
            return j
        j = start_job('download', 0, drive.fetch, src, rel, executor=_DL_EXEC, dedup=False)
        j['key'] = rel
        _DOWNLOADS[p] = j
        return j


def download_state(rel, root=None):
    """The running job preparing a segment clip (download, then cut), or None."""
    src = drive.for_root(root or video_root())
    j = _DOWNLOADS.get(drive.local_path(src, rel)) if src else None
    return j if j and j['state'] in ('queued', 'running') else None


def _wait(j):
    while j['state'] in ('queued', 'running'):
        time.sleep(0.5)
    return j['state'] == 'done'


def queue_upload(video_id):
    return start_job('upload', video_id, upload_annotation, video_id, executor=_UP_EXEC)


def upload_annotation(job, video_id):
    """Upload a finished workflow segment's export to Workflows/Annotations/<Group>/<video>/<NN>_<Action>_<Component>_<UID>/
    on Drive. Runs again if the segment was finished again meanwhile; drive_up is the time of the export that is on
    Drive, drive_dest its folder there."""
    while True:
        v = db.one('SELECT * FROM videos WHERE id=?', video_id)
        while v['status'] == 'saving':
            time.sleep(1)
            v = db.one('SELECT * FROM videos WHERE id=?', video_id)
        if v['status'] != 'done' or v['rejected']:
            return {'skipped': True}
        seg, wrel = segment_now(v)
        if not seg:                 # only workflow segments go to Drive (whole Drive videos are no longer annotated)
            return {'skipped': True}
        dest = segments.dest_rel(seg, wrel)
        local = export_dir(v)
        try:
            if not config.SEGMENT_DEST_ID:
                raise RuntimeError('No Drive folder for finished segments: set ANNOT_SEGMENT_DEST (in annot.env) '
                                   'and restart the server')
            if not os.path.isdir(local):
                raise RuntimeError('The saved files are not where the sheet now puts them: open the segment and '
                                   'Finish it again')
            drive.upload_to(job, config.SEGMENT_DEST_ID, dest, local)
            old = v['drive_dest']
            if old and old != dest:     # Action or Component edited in the sheet: one folder per UID on Drive
                job['phase'] = 'Removing the old folder on Google Drive'
                drive.purge(config.SEGMENT_DEST_ID, old)
                shutil.rmtree(os.path.join(config.EXPORT_DIR, 'Drive', 'Annotations', *old.split('/')), ignore_errors=True)
        except Exception as e:
            db.conn().execute('UPDATE videos SET drive_err=? WHERE id=?', (str(e)[:400], video_id))
            db.event(video_id, 'drive_upload_error', error=str(e)[:400])
            raise
        now = db.one('SELECT updated, status FROM videos WHERE id=?', video_id)
        db.conn().execute('UPDATE videos SET drive_up=?, drive_err=NULL, drive_dest=? WHERE id=?',
                          (v['updated'], dest, video_id))
        shown = f'{config.SEGMENT_DEST_NAME}/{dest}'
        db.event(video_id, 'drive_upload', dest=shown, files=job['total'])
        if now['updated'] == v['updated'] and now['status'] == 'done':
            return {'dest': shown, 'files': job['total']}


def pending_uploads():
    """Finished Drive segments whose current export is not on Drive (not those whose range was changed since)."""
    return [v for v in db.all_("SELECT * FROM videos WHERE status='done' AND rejected IS NULL AND superseded IS NULL "
                               "AND segment IS NOT NULL AND (drive_up IS NULL OR updated > drive_up)") if in_drive(v)]


def upload_job(video_id):
    return next((j for j in list(JOBS.values()) if j['video_id'] == video_id and j['kind'] == 'upload'
                 and j['state'] in ('queued', 'running')), None)


def video_path(rel):
    """Absolute path of a video given relative to the current folder (and only inside it)."""
    root = os.path.realpath(video_root())
    p = os.path.realpath(os.path.join(root, rel))
    if os.path.commonpath([p, root]) != root or not os.path.isfile(p):
        raise FileNotFoundError(rel)
    return p


def frames_dir(video_id):
    return os.path.join(config.DATA_DIR, 'videos', str(video_id), 'frames')


def frame_file(video_id, idx):
    return os.path.join(frames_dir(video_id), f'{idx:05d}.jpg')


def find_video(rel):
    """Database row of a video in the current folder, or None if it was never opened."""
    return db.one('SELECT * FROM videos WHERE key=?', video_key(rel))


def get_or_create_video(rel):
    key = video_key(rel)
    v = db.one('SELECT * FROM videos WHERE key=?', key)
    if v:
        return v
    path = video_path(rel)
    cap = cv2.VideoCapture(path)
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps, n = cap.get(cv2.CAP_PROP_FPS) or 30.0, int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    if w <= 0 or h <= 0:
        raise RuntimeError(f'OpenCV cannot read {rel}')
    s = min(1.0, config.WORK_LONG_SIDE / max(w, h))
    ww, wh = int(round(w * s / 2) * 2), int(round(h * s / 2) * 2)
    folder, name = (rel.rsplit('/', 1) if '/' in rel else ('', rel))
    row = mad_row(rel)
    action = (row.get('category') or '').strip() if row else None
    seg, wrel = segment_of(rel)
    segment = None
    if seg:                         # a workflow segment: its action and its sheet row, as read now
        action = seg['action'] or None
        segment = json.dumps(dict(seg, workflow_rel=wrel))
    now = time.time()
    db.conn().execute('INSERT OR IGNORE INTO videos(key, folder, name, src_w, src_h, fps, frames, work_w, work_h, status,'
                      ' created, updated, db_id, action, segment) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)',
                      (key, folder, name, w, h, fps, n, ww, wh, 'new', now, now, row['id'] if row else None,
                       action, segment))
    return db.one('SELECT * FROM videos WHERE key=?', key)


def video_rel(v):
    """A video's path below its video folder, in its original letter case ('Cut/GX018603.MP4'). The key is
    case-folded on Windows, so names for the export and the metadata lookup come from folder + name."""
    return f"{v['folder']}/{v['name']}" if v['folder'] else v['name']


def link_metadata(v):
    """Attach the metadata-DB row id and its action label to a video opened before they were stored."""
    if v['db_id'] is None and not in_drive(v):
        r = mad.row_for(video_rel(v))
        if r:
            db.conn().execute('UPDATE videos SET db_id=?, action=COALESCE(action, ?) WHERE id=?',
                              (r['id'], (r.get('category') or '').strip() or None, v['id']))
    return db.one('SELECT * FROM videos WHERE id=?', v['id'])


def prefill_objects(v):
    """First open of a video: create the objects its metadata row lists (tool, device, component and the
    hands), so the annotator only clicks on them. Runs once per video, and only if it has no objects yet."""
    if v['prefilled']:
        return
    with db.tx() as c:
        if c.execute('SELECT COUNT(*) FROM objects WHERE video_id=?', (v['id'],)).fetchone()[0] == 0:
            r = None if in_drive(v) else mad.summary(mad.row_for(video_rel(v)))
            if v['segment']:            # a workflow segment: its sheet row (the device is added by the annotator)
                s = json.loads(v['segment'])
                r = {'tool': mad.canonical('TOOL', s['tool']), 'device': '',
                     'component': mad.canonical('COMPONENT', s['component']), 'hands': s['hands']}
            todo = []
            if r:
                for kind, col in (('TOOL', 'tool'), ('DEVICE', 'device'), ('COMPONENT', 'component')):
                    if r[col]:
                        todo.append((kind, r[col]))
                hands = r['hands'] if isinstance(r['hands'], int) else 0
                todo += [('HAND', 'left hand'), ('HAND', 'right hand')] if hands >= 2 else [('HAND', 'hands')] if hands == 1 else []
            for oid, (kind, name) in enumerate(todo, 1):
                c.execute('INSERT INTO objects(video_id, id, cls, name, color, created) VALUES(?,?,?,?,?,?)',
                          (v['id'], oid, kind, name, config.PALETTE[(oid - 1) % len(config.PALETTE)], time.time()))
        c.execute('UPDATE videos SET prefilled=1 WHERE id=?', (v['id'],))


def frames_ready(v):
    return v is not None and v['status'] in ('ready', 'done', 'saving') and os.path.isdir(frames_dir(v['id']))


def upcoming(after=None, files=None):
    """Videos to annotate in folder order, starting right after `after` (or from the top), wrapping around."""
    files = files or list_video_files()
    rows = video_rows_by_key()
    root = video_root()
    i = files.index(after) + 1 if after in files else 0
    for rel in files[i:] + files[:i]:
        if rel != after and is_todo(rel, rows.get(video_key(rel, root))):
            yield rel


def next_video(after):
    """The next video to annotate after `after` in folder order, or None."""
    return next(upcoming(after), None)


def resume_video():
    """Where the annotator continues: the first unfinished video with work in it, else the first video to do."""
    files = list_video_files()
    rows = video_rows_by_key()
    root = video_root()
    for rel in files:
        r = rows.get(video_key(rel, root))
        if r and (r['objects'] or r['accepted']) and is_todo(rel, r):
            return rel
    return next(upcoming(None, files), None)


def video_progress(rel):
    """'ready' | 'extracting' (with done/total) | 'queued' | 'new' for a video in the folder."""
    v = find_video(rel)
    d = download_state(rel)
    if d:
        return {'key': rel, 'state': 'downloading', 'done': d['done'], 'total': d['total'], 'phase': d['phase']}
    if v is None:
        return {'key': rel, 'state': 'new'}
    j = next((j for j in list(JOBS.values()) if j['video_id'] == v['id'] and j['kind'] == 'extract'
              and j['state'] in ('queued', 'running')), None)
    if j:
        return {'key': rel, 'state': 'extracting' if j['state'] == 'running' else 'queued',
                'done': j['done'], 'total': j['total'] or v['frames']}
    return {'key': rel, 'state': 'ready' if frames_ready(v) else 'new'}


def prefetch(after=None, start=None):
    """Extract frames of the next config.PREFETCH_AHEAD unfinished videos in folder order, in the background,
    so opening them is instant: the videos right after `after` (the open video), or from `start` on
    (included; the home page passes the video "Continue" opens). One video at a time, in that order, on its
    own worker (the decoder already uses every core for one video)."""
    def run():
        try:
            files = list_video_files()
            if start in files:
                todo_keys = [start] + list(upcoming(start, files))
            else:
                todo_keys = list(upcoming(after, files))
            todo, first = 0, None
            root = video_root()
            for rel in todo_keys:
                if todo >= config.PREFETCH_AHEAD:
                    break
                if needs_prepare(rel, root):      # a Drive segment: download and cut it first (one at a time here)
                    try:
                        j = prepare_job(rel, root)
                    except FileNotFoundError:
                        continue
                    if j and not _wait(j):
                        continue
                v = get_or_create_video(rel)
                if v['status'] in ('done', 'saving'):
                    continue
                todo += 1
                job = None if frames_ready(v) else start_job('extract', v['id'], extract_frames, v['id'], False, executor=_PREFETCH)
                if first is None:
                    first = (v['id'], job)
            # With room for two videos on the GPU, also load the very next one into SAM2 (the open video
            # stays loaded), so "Next video" starts with a fast first click.
            if after and first and config.MAX_SESSIONS >= 2:
                vid, job = first
                while job is not None and job['state'] in ('queued', 'running'):
                    time.sleep(0.5)
                if job is None or job['state'] == 'done':
                    ENGINE.session(vid)
        except Exception:
            traceback.print_exc()
    threading.Thread(target=in_context(run), daemon=True).start()     # this browser's folder


# ================================================================ jobs
JOBS = {}
_EXEC = ThreadPoolExecutor(max_workers=3)        # work the annotator is waiting for
_PREFETCH = ThreadPoolExecutor(max_workers=1)    # frame extraction for videos further down the folder


_JOBS_LOCK = threading.Lock()


def start_job(kind, video_id, fn, *args, executor=None, dedup=True):
    with _JOBS_LOCK:
        for j in list(JOBS.values()) if dedup else ():          # one job of a kind per video
            if j['video_id'] == video_id and j['kind'] == kind and j['state'] in ('queued', 'running'):
                if executor is None and j.get('background'):
                    if j['state'] == 'queued':
                        j['skip'] = True       # the annotator opened it: don't wait behind the prefetch queue
                        break
                    j['wanted'] = True         # already extracting: load it into SAM2 as soon as it is done
                return j
        job = {'id': uuid.uuid4().hex[:12], 'kind': kind, 'video_id': video_id, 'state': 'queued', 'done': 0, 'total': 0,
               'phase': '', 'cursor': None, 'result': None, 'error': None, 't0': time.time(), 't1': None,
               'background': executor is not None}
        JOBS[job['id']] = job
    db.conn().execute('INSERT INTO jobs VALUES(?,?,?,?,?,?)', (job['id'], video_id, kind, 'queued', None, job['t0']))

    def run():
        with _JOBS_LOCK:                       # so an open of this video can't slip in between check and start
            if job.get('skip'):
                job['state'], job['t1'] = 'skipped', time.time()
                return
            job['state'] = 'running'
        job['t0'] = time.time()
        try:
            job['result'] = fn(job, *args)
            job['state'] = 'done'
        except Exception as e:  # reported to the browser
            traceback.print_exc()
            job['state'], job['error'] = 'error', f'{type(e).__name__}: {e}'
        job['t1'] = time.time()
        db.conn().execute('UPDATE jobs SET state=?, result=? WHERE id=?',
                          (job['state'], json.dumps(job['result'] if job['state'] != 'error' else {'error': job['error']}),
                           job['id']))
    (executor or _EXEC).submit(in_context(run))
    return job


def public_job(j):
    return {k: j[k] for k in ('id', 'kind', 'video_id', 'state', 'done', 'total', 'phase', 'cursor', 'result', 'error')} | \
        {'elapsed': round((j['t1'] or time.time()) - j['t0'], 2)}


def running_jobs(video_id):
    return [public_job(j) for j in list(JOBS.values()) if j['video_id'] == video_id and j['state'] in ('queued', 'running')]


def _foreground_extracting():
    return any(j['kind'] == 'extract' and j['state'] == 'running' and not j['background'] for j in list(JOBS.values()))


# ================================================================ frame extraction
def _extract_once(job, v):
    """Decode the video into <frames>/00000.jpg ... at the working size; returns the frame count. Frames are
    written straight into the final folder (no folder rename, which OneDrive or a virus scanner holding a
    new file can block); the video only counts as extracted once its status is 'ready'."""
    out = frames_dir(v['id'])
    os.makedirs(out, exist_ok=True)
    size = (v['work_w'], v['work_h'])

    def write(i, img):
        if img.shape[1] != size[0] or img.shape[0] != size[1]:
            img = cv2.resize(img, size, interpolation=cv2.INTER_AREA)
        p = os.path.join(out, f'{i:05d}.jpg')
        if not cv2.imwrite(p, img, [cv2.IMWRITE_JPEG_QUALITY, config.JPEG_QUALITY]):
            raise OSError(f'Could not write {p}')

    path = os.path.realpath(v['key'])
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise RuntimeError(f'OpenCV cannot open {path}')
    i = 0
    try:
        with ThreadPoolExecutor(4) as pool:
            pending = []
            while True:
                # a background extraction gives the CPU to a video the annotator is waiting for
                while job['background'] and not job.get('wanted') and _foreground_extracting():
                    job['phase'] = 'Paused for the open video'
                    time.sleep(0.2)
                job['phase'] = 'Extracting frames'
                ok, img = cap.read()
                if not ok:
                    break
                pending.append(pool.submit(write, i, img))
                i += 1
                if len(pending) > 16:            # keep memory bounded: 5.3K frames are 70 MB each
                    pending.pop(0).result()
                job['done'] = i
            for p in pending:
                p.result()
    finally:
        cap.release()
    if i == 0:
        raise RuntimeError(f'No frames could be read from {path}')
    for f in os.listdir(out):                    # frames left by an earlier, longer attempt
        if f.endswith('.jpg') and f[:-4].isdigit() and int(f[:-4]) >= i:
            os.remove(os.path.join(out, f))
    return i


def extract_frames(job, video_id, preload=True):
    """Extract a video's frames once (3 attempts; the error text is kept in the jobs table)."""
    v = db.one('SELECT * FROM videos WHERE id=?', video_id)
    if frames_ready(v):
        return {'frames': v['frames'], 'cached': True}
    # A finished video whose frames were deleted keeps its status (it stays finished and hidden from annotators).
    keep = v['status'] in ('done', 'saving')
    if not keep:
        db.conn().execute("UPDATE videos SET status='extracting' WHERE id=?", (video_id,))
    job['total'] = v['frames']
    for attempt in range(3):
        try:
            job['done'] = 0
            i = _extract_once(job, v)
            break
        except Exception as e:
            traceback.print_exc()
            db.event(video_id, 'extract_error', attempt=attempt + 1, error=f'{type(e).__name__}: {e}')
            if attempt == 2:
                if not keep:
                    db.conn().execute("UPDATE videos SET status='new' WHERE id=?", (video_id,))
                raise
            job['phase'] = 'Retrying'
            time.sleep(1 + 2 * attempt)
    # The decoder's frame count is only an estimate; the extracted count is the truth.
    if keep:
        db.conn().execute('UPDATE videos SET frames=? WHERE id=?', (i, video_id))
    else:
        db.conn().execute("UPDATE videos SET frames=?, status='ready', updated=? WHERE id=?", (i, time.time(), video_id))
    db.event(video_id, 'extract', frames=i, seconds=round(time.time() - job['t0'], 1), background=job['background'])
    if preload or job.get('wanted'):
        ENGINE.preload(video_id)
    return {'frames': i}


# ================================================================ segmentation model of a video
def seg_model(v):
    """The model a video is segmented with ('sam2' or 'sam3', see config.SEG_MODELS): the one it was first opened
    with (videos annotated before SAM 3 was added are SAM2.1's). A video not opened yet (being loaded ahead) gets
    the model last chosen on a home page."""
    m = v['seg_model'] if v else None
    if m in config.SEG_MODELS:
        return m
    m = db.setting('last_seg_model')
    return m if m in config.SEG_MODELS else config.DEFAULT_SEG_MODEL


def take_seg_model(v, model):
    """When a video is opened: a video not segmented yet takes the model chosen on the home page; a video that has
    one keeps it (switching is done on the video's page, switch_seg_model). Returns the video row."""
    if model in config.SEG_MODELS:
        db.set_setting('last_seg_model', model)
    if v['seg_model'] in config.SEG_MODELS:
        return v
    db.conn().execute('UPDATE videos SET seg_model=? WHERE id=?', (model if model in config.SEG_MODELS else seg_model(None), v['id']))
    return db.one('SELECT * FROM videos WHERE id=?', v['id'])


def switch_seg_model(video_id, model):
    """Segment a video with the other model from now on. The clicks are kept and every object with clicks is marked
    not propagated from its first click, so propagating redoes its masks with the new model (and can be undone).
    The masks stay as they are until then. Returns False when the video already uses that model."""
    if model not in config.SEG_MODELS:
        raise ValueError(f'model must be one of {", ".join(config.SEG_MODELS)}')
    v = db.one('SELECT * FROM videos WHERE id=?', video_id)
    old = seg_model(v)
    if v['seg_model'] == model:
        return False
    with db.tx() as c:
        c.execute('UPDATE videos SET seg_model=? WHERE id=?', (model, video_id))
        c.execute('UPDATE objects SET dirty_from = (SELECT MIN(p.frame) FROM prompts p WHERE p.video_id=objects.video_id '
                  'AND p.obj_id=objects.id) WHERE video_id=? AND deleted=0 AND EXISTS(SELECT 1 FROM prompts p '
                  'WHERE p.video_id=objects.video_id AND p.obj_id=objects.id)', (video_id,))
    ENGINE.drop(video_id)
    db.event(video_id, 'seg_model', old=old, new=model)
    return True


# ================================================================ SAM2.1 / SAM 3
class ModelUnavailable(RuntimeError):
    """A video's model could not be loaded (missing weights, ...): the message says why."""


class Engine:
    """The video predictors (SAM2.1 and SAM 3, each loaded the first time a video needs it) and the inference
    state of each open video, built for the video's model."""

    def __init__(self):
        self.preds = {}                  # 'sam2' | 'sam3' -> video predictor
        self.lock = threading.RLock()
        self.sessions = OrderedDict()    # video_id -> inference state (st['seg_model'] says which predictor)
        self.applied = {}                # (video_id, obj_id, frame) -> (points, labels, box) last sent to the model
        self.statuses = {}               # 'sam2' | 'sam3' -> 'loading' | '... ready (x s load)' | error
        self._guard = threading.Lock()
        self._loading = {}               # video_id -> lock held while that video's state is built
        self._model_locks = {m: threading.Lock() for m in config.SEG_MODELS}

    @property
    def status(self):
        """One line for the page header: every model loaded or loading."""
        return ' · '.join(self.model_status(m) for m in config.SEG_MODELS if m in self.statuses) or 'not loaded'

    def model_status(self, model):
        return self.statuses.get(model) or f'{config.SEG_MODELS[model]} not loaded'

    def ctx(self):
        import torch
        return torch.autocast('cuda', dtype=torch.bfloat16) if config.BF16 else contextlib.nullcontext()

    def load_model(self, model=None):
        """Load a model (default: the default model and the one last chosen on a home page). Loading does not
        hold the GPU lock, so videos on the other model keep working meanwhile."""
        if model is None:
            for m in dict.fromkeys((config.DEFAULT_SEG_MODEL, seg_model(None))):
                try:
                    self.load_model(m)
                except Exception:
                    traceback.print_exc()
            return self.preds.get(config.DEFAULT_SEG_MODEL)
        with self._model_locks[model]:
            if model in self.preds:
                return self.preds[model]
            name = config.SEG_MODELS[model]
            self.statuses[model] = f'{name} loading'
            import torch
            if config.BF16:
                torch.backends.cuda.matmul.allow_tf32 = True
                torch.backends.cudnn.allow_tf32 = True
            t0 = time.time()
            try:
                if model == 'sam3':
                    from . import sam3model
                    pred = sam3model.build()
                else:
                    if config.SAM2_DIR not in sys.path:
                        sys.path.insert(0, config.SAM2_DIR)
                    from sam2.build_sam import build_sam2_video_predictor
                    cfg, ck = config.MODELS[config.MODEL]
                    # add_all_frames_to_correct_as_cond: a correction click on an already tracked frame becomes a
                    # conditioning frame, so propagation keeps it instead of overwriting it.
                    pred = build_sam2_video_predictor(
                        cfg, os.path.join(config.SAM2_DIR, 'checkpoints', ck), device='cuda',
                        hydra_overrides_extra=['++model.add_all_frames_to_correct_as_cond=true'])
                    name = f'SAM2.1-{config.MODEL.upper()}'
            except Exception as e:
                self.statuses[model] = f'{name} failed to load: {e}'
                raise ModelUnavailable(self.statuses[model]) from e
            self.preds[model] = pred
            self.statuses[model] = f'{name} {"bf16" if config.BF16 else "fp32"} ready ({time.time() - t0:.1f} s load)'
            return pred

    def drop(self, video_id):
        """Forget a video's inference state (it is built again, from the prompts in the DB, when next needed)."""
        with self.lock:
            if self.sessions.pop(video_id, None) is not None:
                import torch
                torch.cuda.empty_cache()
            self.applied = {k: x for k, x in self.applied.items() if k[0] != video_id}

    def preload(self, video_id):
        """Build the inference state in the background so the first click is fast."""
        threading.Thread(target=self._safe_session, args=(video_id,), daemon=True).start()

    def _safe_session(self, video_id):
        try:
            self.session(video_id)
        except Exception:
            traceback.print_exc()

    def _frames_tensor(self, video_id, offload, model):
        """A video's frames as the model expects them, read by a thread pool and without the GPU lock.
        Uses SAM2's own per-image loader (SAM 3's resizes the same way), so the tensors are identical to
        init_state's; SAM 3 normalises with mean = std = 0.5 instead of ImageNet's."""
        import torch
        from sam2.utils.misc import _load_img_as_tensor
        pred = self.preds[model]
        d = frames_dir(video_id)
        paths = sorted((os.path.join(d, f) for f in os.listdir(d) if f.endswith('.jpg')),
                       key=lambda p: int(os.path.splitext(os.path.basename(p))[0]))
        size = pred.image_size
        images = torch.zeros(len(paths), 3, size, size, dtype=torch.float32)
        h = w = None
        with ThreadPoolExecutor(config.LOAD_THREADS) as ex:
            for i, (img, h, w) in enumerate(ex.map(lambda p: _load_img_as_tensor(p, size), paths)):
                images[i] = img
        if model == 'sam3':
            from .sam3model import IMG_MEAN, IMG_STD
        else:
            IMG_MEAN, IMG_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
        mean = torch.tensor(IMG_MEAN, dtype=torch.float32)[:, None, None]
        std = torch.tensor(IMG_STD, dtype=torch.float32)[:, None, None]
        if not offload:
            images, mean, std = images.to(pred.device), mean.to(pred.device), std.to(pred.device)
        images -= mean
        images /= std
        return images, h, w

    def _new_state(self, images, h, w, offload, model):
        """The same inference state SAM2VideoPredictor.init_state builds, from frames already loaded, plus which
        model it is for (both predictors use SAM2.1's per-object state, see sam3model.py)."""
        pred = self.preds[model]
        dev = pred.device
        st = {'images': images, 'num_frames': len(images), 'offload_video_to_cpu': offload,
              'offload_state_to_cpu': False, 'video_height': h, 'video_width': w, 'device': dev, 'storage_device': dev,
              'point_inputs_per_obj': {}, 'mask_inputs_per_obj': {}, 'cached_features': {}, 'constants': {},
              'obj_id_to_idx': OrderedDict(), 'obj_idx_to_id': OrderedDict(), 'obj_ids': [],
              'output_dict_per_obj': {}, 'temp_output_dict_per_obj': {}, 'frames_tracked_per_obj': {},
              'seg_model': model}
        pred._get_image_feature(st, frame_idx=0, batch_size=1)
        return st

    def pred_for(self, st):
        return self.preds[st['seg_model']]

    @contextlib.contextmanager
    def locked(self, video_id):
        """with engine.locked(vid) as st: -- the video's state with the GPU lock held. The video is loaded
        outside the lock; if it was evicted again before the lock was taken, it is loaded once more."""
        while True:
            self.session(video_id)
            with self.lock:
                st = self.sessions.get(video_id)
                if st is not None:
                    yield st
                    return

    def session(self, video_id):
        """Inference state for a video. Do not call while holding self.lock: frames are read without it, and
        only building the state takes it, so loading one video never blocks clicks on another."""
        v = db.one('SELECT * FROM videos WHERE id=?', video_id)
        model = seg_model(v)
        with self.lock:
            st = self.sessions.get(video_id)
            if st is not None and st['seg_model'] == model:
                self.sessions.move_to_end(video_id)
                return st
        self.load_model(model)
        with self._guard:
            loading = self._loading.setdefault(video_id, threading.Lock())
        with loading:                               # one load per video, however many requests wait for it
            v = db.one('SELECT * FROM videos WHERE id=?', video_id)
            model = seg_model(v)
            with self.lock:
                st = self.sessions.get(video_id)
                if st is not None and st['seg_model'] == model:
                    return st
            if st is not None:                      # built for the other model (loaded ahead, or switched)
                self.drop(video_id)
            self.load_model(model)
            import torch
            if not frames_ready(v):
                raise RuntimeError('Frames are not extracted yet.')
            t0 = time.time()
            offload = v['frames'] > config.OFFLOAD_FRAMES_ABOVE
            images, h, w = self._frames_tensor(video_id, offload, model)
            t_read = time.time() - t0
            with self.lock:
                with torch.inference_mode(), self.ctx():
                    st = self._new_state(images, h, w, offload, model)
                    for p in db.all_('SELECT p.* FROM prompts p JOIN objects o ON o.video_id=p.video_id AND o.id=p.obj_id '
                                     'WHERE p.video_id=? AND o.deleted=0 ORDER BY p.frame', video_id):
                        self._apply(st, video_id, p['obj_id'], p['frame'], json.loads(p['points']), json.loads(p['labels']),
                                    json.loads(p['box']) if p['box'] else None,
                                    rle_decode(json.loads(p['seed'])) if p.get('seed') else None)
                self.sessions[video_id] = st
                while len(self.sessions) > config.MAX_SESSIONS:
                    old, _ = self.sessions.popitem(last=False)
                    self.applied = {k: x for k, x in self.applied.items() if k[0] != old}
                    torch.cuda.empty_cache()
            db.event(video_id, 'session_load', seconds=round(time.time() - t0, 2), read_frames_s=round(t_read, 2))
            return st

    # ------------------------------------------------------------ helpers on the SAM2 state
    @staticmethod
    def _score(st, oid, frame):
        idx = st['obj_id_to_idx'].get(oid)
        if idx is None:
            return 0.0
        for d in (st['temp_output_dict_per_obj'][idx], st['output_dict_per_obj'][idx]):
            out = d['cond_frame_outputs'].get(frame) or d['non_cond_frame_outputs'].get(frame)
            if out is not None:
                return float(out['object_score_logits'].float().max())
        return 0.0

    def _apply(self, st, video_id, oid, frame, points, labels, box, seed=None):
        """Set the prompts of one object on one frame. Returns (mask, score), or None when SAM2 has no
        output for it (the object has no prompts left). seed: a loaded-in mask (annotation from the DB) on this
        frame; SAM2 gets it first, so the clicks correct it instead of starting a new mask, and with no clicks
        left the frame goes back to it."""
        key = (video_id, oid, frame)
        prev = self.applied.get(key)
        known = oid in st['obj_id_to_idx']
        if not points and not box and seed is not None:
            if known:
                self.pred_for(st).clear_all_prompts_in_frame(st, frame, oid, need_output=False)
            _, ids, m = self.pred_for(st).add_new_mask(st, frame, oid, seed)
            self.applied[key] = ([], [], None)
        elif not points and not box:
            self.applied.pop(key, None)
            if not known:
                return None
            idx = st['obj_id_to_idx'][oid]
            has_other = any(f != frame for f in st['point_inputs_per_obj'][idx]) or any(
                f != frame for f in st['mask_inputs_per_obj'][idx])
            if not has_other:
                self.pred_for(st).remove_object(st, oid, need_output=False)
                return None
            _, ids, m = self.pred_for(st).clear_all_prompts_in_frame(st, frame, oid, need_output=True)
        elif (known and prev is not None and box == prev[2] and not box and len(points) == len(prev[0]) + 1
              and points[:-1] == prev[0] and labels[:-1] == prev[1]):
            # one more click: add it incrementally, the way SAM2 is meant to be used interactively
            _, ids, m = self.pred_for(st).add_new_points_or_box(
                st, frame_idx=frame, obj_id=oid, points=np.array(points[-1:], np.float32),
                labels=np.array(labels[-1:], np.int32), clear_old_points=False)
            self.applied[key] = (points, labels, box)
        else:
            # removed or moved a point, or changed the box: start this frame over with the full list
            if known:
                self.pred_for(st).clear_all_prompts_in_frame(st, frame, oid, need_output=False)
            if seed is not None:
                self.pred_for(st).add_new_mask(st, frame, oid, seed)    # the clicks below refine this mask
            kw = {}
            if points:
                kw['points'], kw['labels'] = np.array(points, np.float32), np.array(labels, np.int32)
            if box:
                kw['box'] = np.array(box, np.float32)
            _, ids, m = self.pred_for(st).add_new_points_or_box(st, frame_idx=frame, obj_id=oid, clear_old_points=True, **kw)
            self.applied[key] = (points, labels, box)
        k = list(ids).index(oid)
        return (m[k, 0] > 0).cpu().numpy(), self._score(st, oid, frame)

    # ------------------------------------------------------------ actions
    def set_prompt(self, video_id, oid, frame, points, labels, box):
        import torch
        t0 = time.perf_counter()
        # A first click on a loaded-in mask (src 'import') keeps that mask as the frame's seed
        had = db.one('SELECT seed FROM prompts WHERE video_id=? AND obj_id=? AND frame=?', video_id, oid, frame)
        seed_rle = had['seed'] if had else None
        if had is None and (points or box):
            m = db.one("SELECT rle FROM masks WHERE video_id=? AND obj_id=? AND frame=? AND src='import' AND area>0",
                       video_id, oid, frame)
            seed_rle = m['rle'] if m else None
        seed = rle_decode(json.loads(seed_rle)) if seed_rle else None
        with self.locked(video_id) as st:
            if self.applied.get((video_id, oid, frame)) == (points, labels, box):
                return 0.0          # same prompts as SAM2 already has: nothing changes
            with torch.inference_mode(), self.ctx():
                res = self._apply(st, video_id, oid, frame, points, labels, box, seed)
        ms = (time.perf_counter() - t0) * 1000
        v = db.one('SELECT work_w, work_h FROM videos WHERE id=?', video_id)
        with db.tx() as c:
            if points or box or seed_rle:
                c.execute('INSERT OR REPLACE INTO prompts(video_id, obj_id, frame, points, labels, box, updated, seed) '
                          'VALUES(?,?,?,?,?,?,?,?)', (video_id, oid, frame, json.dumps(points), json.dumps(labels),
                                                      json.dumps(box) if box else None, time.time(), seed_rle))
            else:
                c.execute('DELETE FROM prompts WHERE video_id=? AND obj_id=? AND frame=?', (video_id, oid, frame))
            if res is not None and not points and not box and seed is not None:
                db.put_mask(c, video_id, oid, frame, describe(seed, 10.0), 'import')     # clicks undone: the loaded mask
            elif res is not None:
                db.put_mask(c, video_id, oid, frame, describe(*res), 'click')
            else:
                c.execute("DELETE FROM masks WHERE video_id=? AND obj_id=? AND frame=? AND src='click'", (video_id, oid, frame))
            c.execute('UPDATE objects SET dirty_from = MIN(COALESCE(dirty_from, ?), ?) WHERE video_id=? AND id=?',
                      (frame, frame, video_id, oid))
            recompute_flags(c, video_id, oid, [frame, frame + 1], v['work_w'], v['work_h'])
        db.event(video_id, 'prompt', obj=oid, frame=frame, points=len(points), box=bool(box), ms=round(ms, 1))
        return ms

    def remove_object(self, video_id, oid):
        with self.lock:
            st = self.sessions.get(video_id)
            if st is not None and oid in st['obj_id_to_idx']:
                import torch
                with torch.inference_mode(), self.ctx():
                    self.pred_for(st).remove_object(st, oid, need_output=False)
            self.applied = {k: v for k, v in self.applied.items() if not (k[0] == video_id and k[1] == oid)}

    def propagate(self, job, video_id, direction):
        import torch
        job['phase'] = 'Loading the video'
        with self.locked(video_id) as st:
            v = db.one('SELECT * FROM videos WHERE id=?', video_id)
            dirty = {r['id']: r['dirty_from'] for r in db.all_(
                'SELECT id, dirty_from FROM objects WHERE video_id=? AND deleted=0 AND dirty_from IS NOT NULL', video_id)}
            tracked = [o for o in dirty if o in st['obj_id_to_idx']]
            if not tracked:
                db.conn().execute('UPDATE objects SET dirty_from=NULL WHERE video_id=?', (video_id,))
                return {'objs': [], 'frames': 0, 'msg': 'Nothing to propagate: add points first.'}
            n = st['num_frames']
            start = min(dirty[o] for o in tracked)
            earlier = [r['frame'] for r in db.all_(
                f'SELECT frame FROM prompts WHERE video_id=? AND frame<? AND obj_id IN ({",".join("?" * len(tracked))})',
                video_id, start, *tracked)]
            back_to = max(earlier, default=0)
            back = direction == 'both' and start > back_to
            job['total'] = (n - start) + ((start - back_to) if back else 0)
            idx = {o: st['obj_id_to_idx'][o] for o in tracked}
            snap = set()
            buf = []
            t0 = time.time()

            def flush():
                with db.tx() as c:
                    for f, o, d in buf:
                        if (o, f) not in snap:
                            r = c.execute('SELECT * FROM masks WHERE video_id=? AND obj_id=? AND frame=?', (video_id, o, f)).fetchone()
                            c.execute('INSERT OR REPLACE INTO snapshots VALUES(?,?,?,?)',
                                      (job['id'], o, f, json.dumps(dict(r)) if r else None))
                            snap.add((o, f))
                        db.put_mask(c, video_id, o, f, d, 'prop')
                buf.clear()

            def take(f, ids, m):
                ids = list(ids)
                for o in tracked:
                    k = ids.index(o)
                    mask = (m[k, 0] > 0).cpu().numpy()
                    buf.append((f, o, describe(mask, self._score(st, o, f))))
                job['done'] += 1
                job['cursor'] = f
                if len(buf) >= 16 * len(tracked):
                    flush()

            with torch.inference_mode(), self.ctx():
                job['phase'] = 'Propagating forward'
                for f, ids, m in self.pred_for(st).propagate_in_video(st, start_frame_idx=start):
                    take(f, ids, m)
                if back:
                    job['phase'] = 'Propagating backward'
                    for f, ids, m in self.pred_for(st).propagate_in_video(st, start_frame_idx=start, reverse=True,
                                                                  max_frame_num_to_track=start - back_to):
                        if f == start:
                            continue
                        take(f, ids, m)
            flush()
            seconds = time.time() - t0

        job['phase'] = 'Checking masks'
        unaccepted = []
        with db.tx() as c:
            for o in tracked:
                recompute_flags(c, video_id, o, None, v['work_w'], v['work_h'])
            # accepted frames whose mask changed go back to review
            acc = {r[0] for r in c.execute('SELECT frame FROM reviews WHERE video_id=?', (video_id,))}
            for (o, f) in sorted(snap):
                if f not in acc or f in unaccepted:
                    continue
                old = c.execute('SELECT row FROM snapshots WHERE job_id=? AND obj_id=? AND frame=?', (job['id'], o, f)).fetchone()[0]
                new = c.execute('SELECT rle FROM masks WHERE video_id=? AND obj_id=? AND frame=?', (video_id, o, f)).fetchone()[0]
                if old is None or iou(rle_decode(json.loads(json.loads(old)['rle'])), rle_decode(json.loads(new))) < config.REVIEW_RESET_IOU:
                    unaccepted.append(f)
            unaccepted.sort()
            c.executemany('DELETE FROM reviews WHERE video_id=? AND frame=?', [(video_id, f) for f in unaccepted])
            c.executemany('UPDATE objects SET dirty_from=NULL WHERE video_id=? AND id=?', [(video_id, o) for o in dirty])
        res = {'objs': tracked, 'frames': job['done'], 'start': start, 'back_to': back_to if back else start,
               'seconds': round(seconds, 1), 'ms_per_frame': round(1000 * seconds / max(1, job['done'])),
               'unaccepted': unaccepted, 'dirty': {str(o): dirty[o] for o in tracked}}
        db.event(video_id, 'propagate', **{k: res[k] for k in ('objs', 'frames', 'start', 'seconds')}, unaccepted=len(unaccepted))
        return res


ENGINE = Engine()


def revert_job(video_id, job_id):
    """Put back the masks a propagation replaced, and the frames it sent back to review."""
    j = db.one('SELECT * FROM jobs WHERE id=? AND video_id=?', job_id, video_id)
    if not j or j['kind'] != 'propagate' or j['state'] != 'done':
        raise ValueError('That propagation cannot be undone.')
    res = json.loads(j['result'])
    with db.tx() as c:
        for r in c.execute('SELECT obj_id, frame, row FROM snapshots WHERE job_id=?', (job_id,)).fetchall():
            if r['row'] is None:
                c.execute('DELETE FROM masks WHERE video_id=? AND obj_id=? AND frame=?', (video_id, r['obj_id'], r['frame']))
            else:
                d = json.loads(r['row'])
                c.execute('INSERT OR REPLACE INTO masks VALUES(?,?,?,?,?,?,?,?,?,?,?)', tuple(d[k] for k in (
                    'video_id', 'obj_id', 'frame', 'score', 'area', 'bbox', 'polys', 'rle', 'flags', 'iou_prev', 'src')))
        c.executemany('INSERT OR IGNORE INTO reviews VALUES(?,?,?)', [(video_id, f, time.time()) for f in res.get('unaccepted', [])])
        # The model state still holds the newer result, so the objects need propagating again.
        for o, f in res.get('dirty', {}).items():
            c.execute('UPDATE objects SET dirty_from = MIN(COALESCE(dirty_from, ?), ?) WHERE video_id=? AND id=?', (f, f, video_id, int(o)))
        c.execute("UPDATE jobs SET state='reverted' WHERE id=?", (job_id,))
    db.event(video_id, 'revert', job=job_id)
    return res


# ================================================================ flags and issues
def recompute_flags(c, video_id, oid, frames, w, h):
    """Recompute flags for frames of one object (all frames when frames is None)."""
    rows = {r['frame']: dict(r) for r in c.execute(
        'SELECT frame, score, area, polys, rle FROM masks WHERE video_id=? AND obj_id=? ORDER BY frame', (video_id, oid))}
    todo = sorted(rows) if frames is None else [f for f in frames if f in rows]
    cache = {}

    def m(f):
        if f not in cache:
            cache[f] = rle_decode(json.loads(rows[f]['rle']))
        return cache[f]

    for f in todo:
        cur = rows[f]
        cur['polys'] = json.loads(cur['polys']) if isinstance(cur['polys'], str) else cur['polys']
        prev = rows.get(f - 1)
        pi = None
        if prev is not None:
            prev = dict(prev)
            prev['polys'] = json.loads(prev['polys']) if isinstance(prev['polys'], str) else prev['polys']
            if cur['area'] or prev['area']:
                pi = round(iou(m(f), m(f - 1)), 3)
        fl = frame_flags(cur, prev, pi, w, h)
        c.execute('UPDATE masks SET flags=?, iou_prev=? WHERE video_id=? AND obj_id=? AND frame=?',
                  (json.dumps(fl), pi, video_id, oid, f))


def issues_for(video_id):
    objs = [o['id'] for o in db.all_('SELECT id FROM objects WHERE video_id=? AND deleted=0', video_id)]
    dis = {}
    for r in db.all_('SELECT obj_id, frame FROM dismissals WHERE video_id=?', video_id):
        dis.setdefault(r['obj_id'], set()).add(r['frame'])
    out = []
    for o in objs:
        fl = [(r['frame'], json.loads(r['flags'])) for r in db.all_(
            "SELECT frame, flags FROM masks WHERE video_id=? AND obj_id=? AND flags != '[]' ORDER BY frame", video_id, o)]
        for i in group_issues(fl, o):
            i['dismissed'] = all(f in dis.get(o, ()) for f in i['frames'])
            del i['frames']
            out.append(i)
    return sorted(out, key=lambda i: (i['from'], i['o']))


# ================================================================ COCO export
def class_lists():
    """Class names offered in the picker per object kind: the metadata DB vocabulary (most common first),
    plus any name added later."""
    return mad.class_lists()


def hand_side(o):
    n = (o['name'] or '').lower()
    return 'left' if n.startswith('left') else 'right' if n.startswith('right') else None


def export_size(v):
    """Saved frame size: EXPORT_WIDTH wide, height from the video's aspect ratio (640 x 360 for 16:9)."""
    w = config.EXPORT_WIDTH
    return w, int(round(w * v['src_h'] / v['src_w'] / 2) * 2)


def export_names(v):
    """(<Folder>, <v<db id>_<stem>>) of the per-video export folder, as in MAD-DetectionSegmentation. A video
    loaded in from an annotation already in the DB keeps that annotation's folder (v<old N>_<stem>), so its
    corrections replace it on the cluster instead of adding a second folder for the same video."""
    seg, wrel = segment_now(v)
    if seg:                                 # a workflow segment: <video stem>_<NN>_<UID>
        return '', '', segments.seg_stem(seg, wrel)
    rel = video_rel(v)
    parts = rel.split('/')
    folder = parts[-2] if len(parts) >= 2 else 'Unsorted'
    stem = os.path.splitext(parts[-1])[0]
    pp = (v.get('published_path') or '').replace('\\', '/').strip('/').split('/')
    if v.get('imported') and len(pp) == 4 and pp[0] == config.PUBLISH_ANN_ROOT and pp[3] == 'annotations.json':
        return pp[1], pp[2], stem
    return folder, (f"v{v['db_id']}_{stem}" if v['db_id'] else stem), stem


def export_dir(v):
    """Local folder of a video's export: <EXPORT_DIR>/MAD-DetectionSegmentation/<Folder>/<v<N>_<stem>>, or for a
    workflow segment <EXPORT_DIR>/Drive/Annotations/<Group>/<video stem>/<NN>_<Action>_<Component>_<UID> (as on Drive)."""
    seg, wrel = segment_now(v)
    if seg:
        return os.path.join(config.EXPORT_DIR, 'Drive', 'Annotations', *segments.dest_rel(seg, wrel).split('/'))
    folder, sub, _ = export_names(v)
    return os.path.join(config.EXPORT_DIR, 'MAD-DetectionSegmentation', folder, sub)


def coco(video_id, frames=None, fmt='polygon', short=False):
    """annotations.json in the format of MAD-DetectionSegmentation/<Folder>/v<N>_<stem>/annotations.json:
    images numbered from 0 (frames with at least one object), file_name <stem>_<frame:05d>.jpg, polygons as
    lists of [x, y] points, hands as category 10 "hands". Added on top of the old format (old readers ignore
    them): `info` (video, metadata-DB id, clip action, objects; an object with no mask is listed with
    annotated: false and still counts in tool/device/component/hands), and per annotation `instance_id` (the same
    object across the video) and `hand_side` (hands only)."""
    v = db.one('SELECT * FROM videos WHERE id=?', video_id)
    ow, oh = export_size(v)
    sx, sy = ow / v['work_w'], oh / v['work_h']
    objs = {o['id']: o for o in db.all_('SELECT * FROM objects WHERE video_id=? AND deleted=0 ORDER BY id', video_id)}
    cat = {oid: mad.category_id(o['cls'], o['name']) for oid, o in objs.items()}
    _, _, stem = export_names(v)
    rows = [r for r in db.all_('SELECT * FROM masks WHERE video_id=? AND area>0 ORDER BY frame, obj_id', video_id)
            if r['obj_id'] in objs and (frames is None or r['frame'] in frames)]
    images, anns = {}, []
    for r in rows:
        f, o = r['frame'], objs[r['obj_id']]
        if f not in images:
            images[f] = {'id': len(images), 'file_name': f'{stem}_{f:05d}.jpg', 'width': ow, 'height': oh}
        x, y, w, h = json.loads(r['bbox'])
        a = {'id': len(anns), 'image_id': images[f]['id'], 'category_id': cat[o['id']],
             'bbox': [round(x * sx, 2), round(y * sy, 2), round(w * sx, 2), round(h * sy, 2)],
             'area': round(r['area'] * sx * sy, 2), 'iscrowd': 0}
        if fmt == 'rle':
            m = rle_decode(json.loads(r['rle']))
            m = cv2.resize(m.astype(np.uint8), (ow, oh), interpolation=cv2.INTER_NEAREST).astype(bool)
            a['segmentation'], a['area'] = rle_encode(m), int(m.sum())
        else:
            polys = [[[round(p[i] * sx, 2), round(p[i + 1] * sy, 2)] for i in range(0, len(p) - 1, 2)]
                     for p in json.loads(r['polys'])]
            if short:
                polys = [p[:4] + ['…'] if len(p) > 4 else p for p in polys]
            a['segmentation'] = polys
        a['instance_id'] = o['id']
        if o['cls'] == 'HAND':
            a['hand_side'] = hand_side(o)
        anns.append(a)
    src, drel = drive.for_key(v['key'])
    meta = None if src else mad.summary(mad.row_for(video_rel(v)))
    masked ={r['obj_id'] for r in db.all_('SELECT DISTINCT obj_id FROM masks WHERE video_id=? AND area>0', video_id)}
    by_kind = lambda k: sorted({mad.canonical(k, o['name']) for o in objs.values() if o['cls'] == k})
    model = config.SEG_MODELS[seg_model(v)]
    info = {'description': f'MAD detection/segmentation annotations (web annotator, {model})',
            'model': model,           # the model the video was last segmented with (switches are in the events)
            'video_path': f"{src['name']}/{drel}" if src else meta['video_path'] if meta
            else 'MaintenanceActionDataset/' + video_rel(v),
            **({'source': 'google_drive', 'drive_folder_id': src['id'],
                'drive_file_id': (drive.file_info(src, drel) or {}).get('id')} if src else {}),
            'db_id': v['db_id'], 'action': v['action'] or '',
            'tool': ', '.join(by_kind('TOOL')), 'device': ', '.join(by_kind('DEVICE')),
            'component': ', '.join(by_kind('COMPONENT')),
            'hands': sum(1 for o in objs.values() if o['cls'] == 'HAND'),
            'objects': [{'instance_id': o['id'], 'category_id': cat[o['id']], 'name': mad.canonical(o['cls'], o['name'])
                         if o['cls'] != 'HAND' else 'hands', 'supercategory': o['cls'] if o['cls'] != 'HAND' else 'TOOL',
                         **({'hand_side': hand_side(o)} if o['cls'] == 'HAND' else {}),
                         'annotated': o['id'] in masked} for o in objs.values()],   # False: in the video's labels, no masks
            'fps': v['fps'], 'frames': v['frames'], 'source_size': [v['src_w'], v['src_h']],
            'segmentation': 'rle' if fmt == 'rle' else 'polygon [[x, y], ...]',
            'created': time.strftime('%Y-%m-%d %H:%M:%S')}
    seg, wrel = segment_now(v)
    if seg:                 # a workflow segment: where it comes from, and its row as typed in the sheet
        info.pop('drive_folder_id', None)
        workflow = f"{seg['group']}/{seg['video_name'] or wrel.rsplit('/', 1)[-1]}"
        info.update({'source': 'google_drive_segment', 'video_path': workflow, 'workflow_video': workflow,
                     'drive_file_id': seg['video_id'] or (drive.file_info(src, wrel) or {}).get('id') if src else seg['video_id'],
                     'sheet_id': (src or {}).get('sheet'), 'action_uid': seg['uid'], 'action_index': seg['index'],
                     'start_frame': seg['start_f'], 'end_frame': seg['end_f'], 'start_s': seg['start_s'],
                     'end_s': seg['end_s'], 'source_fps': seg['fps'], 'segment_video': f'{stem}.mp4',
                     'sheet_action': seg['action'], 'sheet_tool': seg['tool'], 'sheet_component': seg['component'],
                     'sheet_hands': seg['hands'], 'notes': seg.get('notes') or ''})
    return {'images': list(images.values()), 'annotations': anns, 'categories': mad.categories(), 'info': info}


def _bgr(hexcol):
    h = hexcol.lstrip('#')
    return int(h[4:6], 16), int(h[2:4], 16), int(h[0:2], 16)


def draw_masks(v, f, img, objs):
    """Frame f of video v (img, any size) with its masks drawn: colour fill, outline and class name."""
    oh, ow = img.shape[:2]
    drawn = img.copy()
    for r in db.all_('SELECT obj_id, rle, bbox FROM masks WHERE video_id=? AND frame=? AND area>0', v['id'], f):
        o = objs.get(r['obj_id'])
        if not o:
            continue
        m = cv2.resize(rle_decode(json.loads(r['rle'])).astype(np.uint8), (ow, oh), interpolation=cv2.INTER_NEAREST)
        col = _bgr(o['color'])
        over = drawn.copy()
        over[m > 0] = col
        drawn = cv2.addWeighted(over, 0.45, drawn, 0.55, 0)
        cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(drawn, cs, -1, col, 1)
        x, y, _, _ = [round(c * ow / v['work_w']) for c in json.loads(r['bbox'])]
        label = o['name'] or o['cls'].lower()
        cv2.putText(drawn, label, (x, max(12, y - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(drawn, label, (x, max(12, y - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.4, col, 1, cv2.LINE_AA)
    return drawn


def thumb(video_id, f, width=320):
    """JPEG bytes of frame f with its masks, `width` px wide (the annotated-videos list), or None."""
    v = db.one('SELECT * FROM videos WHERE id=?', video_id)
    if not v or not 0 <= f < (v['frames'] or 0):
        return None
    img = cv2.imread(frame_file(video_id, f))
    if img is None:
        return None
    h = int(round(img.shape[0] * width / img.shape[1] / 2) * 2)
    img = cv2.resize(img, (width, h), interpolation=cv2.INTER_AREA)
    objs = {o['id']: o for o in db.all_('SELECT * FROM objects WHERE video_id=? AND deleted=0', video_id)}
    ok, buf = cv2.imencode('.jpg', draw_masks(v, f, img, objs), [cv2.IMWRITE_JPEG_QUALITY, 82])
    return buf.tobytes() if ok else None


def finish(job, video_id, fmt, vis=False, was_done=False):
    """Runs in the background while the annotator goes on to the next video. The video is in status 'saving'
    (hidden like a finished one) until the files are written; if writing fails it goes back to 'ready', so it
    shows up in the list again. A finished video that was corrected and failed to save again stays finished
    (its earlier files are kept), marked as changed."""
    try:
        res = _write_export(job, video_id, fmt, vis)
        v = db.one('SELECT * FROM videos WHERE id=?', video_id)
        if in_drive(v):                    # a Google Drive video: its annotation goes back to Drive
            res['upload'] = public_job(queue_upload(video_id))
        return res
    except Exception:
        if was_done:
            db.conn().execute("UPDATE videos SET status='done', edited=? WHERE id=? AND status='saving'",
                              (time.time(), video_id))
        else:
            db.conn().execute("UPDATE videos SET status='ready' WHERE id=? AND status='saving'", (video_id,))
        raise


def _write_export(job, video_id, fmt, vis):
    """Write <EXPORT_DIR>/MAD-DetectionSegmentation/<Folder>/v<db id>_<stem>/ with annotations.json, images/
    (the annotated frames at the export size) and, if vis, vis/ (the same frames with masks drawn).
    Finishing again replaces the folder's earlier images and vis."""
    t0 = time.time()
    v = db.one('SELECT * FROM videos WHERE id=?', video_id)
    _, _, stem = export_names(v)
    out = export_dir(v)
    for d in ('images', 'vis'):
        shutil.rmtree(os.path.join(out, d), ignore_errors=True)
    os.makedirs(out, exist_ok=True)
    if v['segment']:        # a workflow segment: its clip is saved with it (the frames of annotations.json)
        for f in os.listdir(out):
            if f.lower().endswith('.mp4'):
                os.remove(os.path.join(out, f))
        job['phase'] = 'Saving the segment video'
        shutil.copyfile(os.path.realpath(v['key']), os.path.join(out, f'{stem}.mp4'))
    job['phase'] = 'Writing annotations'
    data = coco(video_id, fmt=fmt)
    tmp = os.path.join(out, 'annotations.json.tmp')
    with open(tmp, 'w') as fh:
        json.dump(data, fh)
    os.replace(tmp, os.path.join(out, 'annotations.json'))
    written = 0
    if config.EXPORT_IMAGES:
        job['phase'] = 'Writing images'
        ow, oh = export_size(v)
        objs = {o['id']: o for o in db.all_('SELECT * FROM objects WHERE video_id=? AND deleted=0', video_id)}
        os.makedirs(os.path.join(out, 'images'), exist_ok=True)
        if vis:
            os.makedirs(os.path.join(out, 'vis'), exist_ok=True)
        frames = sorted(int(im['file_name'].rsplit('_', 1)[1][:5]) for im in data['images'])
        job['total'], job['done'] = len(frames), 0
        for f in frames:
            img = cv2.imread(frame_file(video_id, f))
            img = cv2.resize(img, (ow, oh), interpolation=cv2.INTER_AREA)
            name = f'{stem}_{f:05d}.jpg'
            cv2.imwrite(os.path.join(out, 'images', name), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
            if vis:
                drawn = draw_masks(v, f, img, objs)
                cv2.imwrite(os.path.join(out, 'vis', name), drawn, [cv2.IMWRITE_JPEG_QUALITY, 85])
            written += 1
            job['done'] = written
    # 'updated' is when the saved state was read, so a change made while the files were written stays "edited"
    db.conn().execute("UPDATE videos SET status='done', updated=?, edited=CASE WHEN edited > ? THEN edited END "
                      "WHERE id=?", (t0, t0, video_id))
    db.event(video_id, 'finish', annotations=len(data['annotations']), images=written, vis=bool(vis), dir=out)
    return {'dir': out, 'annotations': len(data['annotations']), 'images': written, 'vis': bool(vis)}
