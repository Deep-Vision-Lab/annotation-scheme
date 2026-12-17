"""Web annotator: FastAPI app.

Run from the Annotation-Scheme folder:
    python -m uvicorn webapp.server:app --host 127.0.0.1 --port 8000
then open http://127.0.0.1:8000
"""
import base64
import hmac
import json
import os
import subprocess
import threading
import time
import urllib.parse
from contextlib import asynccontextmanager
from typing import List, Optional

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from . import config, db, drive, engine, mad, oldann, publish, segments, sheet
from .engine import ENGINE

STATIC = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'static')


@asynccontextmanager
async def lifespan(app):
    db.init()
    # Videos left mid-extraction by a previous run are extracted again when opened.
    db.conn().execute("UPDATE videos SET status='new' WHERE status='extracting'")
    # A save cut off by a restart: the video goes back to the list and is finished again from there.
    db.conn().execute("UPDATE videos SET status='ready' WHERE status='saving'")
    threading.Thread(target=ENGINE.load_model, daemon=True).start()
    # Finished Google Drive videos whose annotation is not on Drive yet (the server stopped, or it failed)
    for v in engine.pending_uploads():
        engine.queue_upload(v['id'])
    yield


app = FastAPI(title='Annotator', lifespan=lifespan)
app.mount('/static', StaticFiles(directory=STATIC), name='static')


@app.exception_handler(engine.ModelUnavailable)
def model_unavailable(request: Request, e: engine.ModelUnavailable):
    return JSONResponse({'detail': f'{e} Switch the video to the other model in its header menu.'}, status_code=503)

LOCAL_CLIENTS = {'127.0.0.1', '::1'}


@app.middleware('http')
async def password(request, call_next):
    """With a password set (python -m webapp.serve), every request from another PC needs it (HTTP Basic: the
    browser asks once, any user name, then sends it with every request). This PC itself needs none."""
    if config.PASSWORD and (request.client is None or request.client.host not in LOCAL_CLIENTS):
        ok = False
        h = request.headers.get('authorization', '')
        if h[:6].lower() == 'basic ':
            try:
                pw = base64.b64decode(h[6:]).decode('utf-8', 'replace').partition(':')[2]
                ok = hmac.compare_digest(pw.encode(), config.PASSWORD.encode())
            except ValueError:
                ok = False
        if not ok:
            return Response('The annotator needs its password.', status_code=401, media_type='text/plain',
                            headers={'WWW-Authenticate': 'Basic realm="Annotator", charset="UTF-8"'})
    return await call_next(request)


ROOT_COOKIE = 'annot_folder'


@app.middleware('http')
async def browser_folder(request, call_next):
    """The video folder this browser chose (cookie set by PUT /api/folder), so annotators on different PCs each
    see their own videos, e.g. each their own Google Drive folder."""
    p = urllib.parse.unquote(request.cookies.get(ROOT_COOKIE, ''))
    token = engine.ROOT.set(p if p and os.path.isdir(p) else None)
    try:
        return await call_next(request)
    finally:
        engine.ROOT.reset(token)


def use_folder(request, response, root):
    """Make `root` this browser's video folder (for a year). Chosen on the server PC itself, it is also the
    folder of browsers that chose none."""
    engine.ROOT.set(root)
    response.set_cookie(ROOT_COOKIE, urllib.parse.quote(root), max_age=365 * 86400, samesite='lax',
                        secure=request.url.scheme == 'https', httponly=True)
    if request.client is not None and request.client.host in LOCAL_CLIENTS:
        db.set_setting('video_root', root)


def video_or_404(vid):
    v = db.one('SELECT * FROM videos WHERE id=?', vid)
    if not v:
        raise HTTPException(404, 'Unknown video')
    return v


def object_or_404(vid, oid):
    o = db.one('SELECT * FROM objects WHERE video_id=? AND id=?', vid, oid)
    if not o:
        raise HTTPException(404, 'Unknown object')
    return o


def busy(vid):
    return any(j['kind'] in ('propagate', 'finish', 'extract') for j in engine.running_jobs(vid))


def changed(vid):
    """A finished video was corrected: its saved files are out of date until it is finished again."""
    db.conn().execute("UPDATE videos SET edited=? WHERE id=? AND status IN ('done', 'saving')", (time.time(), vid))


# ---------------------------------------------------------------- pages and frames
@app.get('/')
def index():
    return FileResponse(os.path.join(STATIC, 'index.html'), headers={'Cache-Control': 'no-cache'})


@app.get('/frames/{vid}/{idx}.jpg')
def frame(vid: int, idx: int):
    p = engine.frame_file(vid, idx)
    if not os.path.isfile(p):
        raise HTTPException(404)
    return FileResponse(p, media_type='image/jpeg', headers={'Cache-Control': 'max-age=86400'})


@app.get('/api/v/{vid}/thumb.jpg')
def thumb(vid: int, f: int, w: int = 320):
    """Frame f with its current masks drawn (the annotated-videos list). The page adds the save time to the
    URL, so a cached picture is replaced when the video is finished again."""
    b = engine.thumb(vid, f, max(80, min(w, 960)))
    if b is None:
        raise HTTPException(404)
    return Response(b, media_type='image/jpeg', headers={'Cache-Control': 'max-age=3600'})


# ---------------------------------------------------------------- videos
@app.get('/api/status')
def status():
    import torch
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'no GPU'
    return {'model': ENGINE.status, 'gpu': gpu, 'sessions': list(ENGINE.sessions),
            'models': [{'id': m, 'name': n, 'status': ENGINE.model_status(m)} for m, n in config.SEG_MODELS.items()],
            'default_model': engine.seg_model(None)}


def folder_info():
    root = engine.video_root()
    src = drive.for_root(root)
    gd = None
    if src:
        sid = src.get('sheet')
        gd = {'name': src['name'], 'link': src['link'], 'signed_in': drive.logged_in(), 'files': len(src['files']),
              'here': sum(drive.here(src, f['rel']) for f in src['files']),
              'uploads': len(engine.pending_uploads()), 'login': drive.login_command(),
              'dest': config.SEGMENT_DEST_NAME,
              'sheet': dict(sheet.status(sid), segments=len(segments.by_rel(src)),
                            unsegmented=len(segments.unsegmented(src)), problems=len(segments.problems(src)))
              if sid else None}
    return {'path': src['link'] if src else root, 'exists': os.path.isdir(root),
            'sheet_default': (lambda s: sheet.link(s) if s else '')(db.setting('last_sheet') or config.SHEET_DEFAULT),
            'demo': db.norm(root) == db.norm(config.DEMO_VIDEO_ROOT),
            'dataset': db.norm(root) == db.norm(config.MAD_DATASET), 'dataset_exists': os.path.isdir(config.MAD_DATASET),
            'metadata': len(mad._load()['rows']), 'hide_annotated': config.HIDE_ANNOTATED,
            'prefetch_ahead': config.PREFETCH_AHEAD, 'drive': gd}


@app.get('/api/folder')
def get_folder():
    return folder_info()


class FolderBody(BaseModel):
    path: str
    sheet: str = ''           # the segments sheet of a Google Drive folder (empty: the last one used)


@app.put('/api/folder')
def set_folder(b: FolderBody, request: Request, response: Response):
    """Point this browser at a folder of videos (searched recursively). 'demo' = the bundled demo_data,
    'dataset' = MaintenanceActionDataset on the cluster mount. A Google Drive folder link: its videos, downloaded
    when opened (drive.py), annotated segment by segment from the segments sheet `sheet`. Each browser keeps its
    own folder (cookie)."""
    if drive.is_link(b.path):
        try:
            src = drive.add(b.path.strip(), b.sheet)
        except drive.DriveError as e:
            raise HTTPException(400, str(e))
        use_folder(request, response, src['root'])
        engine.prefetch(start=engine.resume_video())
        return folder_info()
    special = {'demo': config.DEMO_VIDEO_ROOT, 'dataset': config.MAD_DATASET}
    p = special.get(b.path.strip().lower()) or os.path.expanduser(b.path.strip().strip('"'))
    if not os.path.isdir(p):
        remote = request.client is None or request.client.host not in LOCAL_CLIENTS
        raise HTTPException(400, f'Folder not found on the annotator server: {p}.' + (
            ' A folder on your own PC (or in Google Drive for desktop, G:\\My Drive\\...) is not visible to the '
            'server: open the folder in Google Drive in the browser, copy its link (Share → Copy link) and paste '
            'that here.' if remote else ''))
    if not engine.list_video_files(p, fresh=True):
        raise HTTPException(400, f'No videos ({", ".join(config.VIDEO_EXTS)}) in {p}')
    use_folder(request, response, os.path.realpath(p))
    engine.prefetch(start=engine.resume_video())
    return folder_info()


def video_rows(show_annotated=False):
    """Videos in the current folder with their progress, in annotation order, and how many annotated videos
    were left out (they are hidden from annotators unless show_annotated)."""
    root = engine.video_root()
    src = drive.for_root(root)
    rows = engine.video_rows_by_key()
    jobs = {j['video_id']: j for j in list(engine.JOBS.values()) if j['kind'] == 'extract' and j['state'] in ('queued', 'running')}
    out, hidden = [], 0
    segs = segments.by_rel(src) if src else {}
    for rel in engine.list_video_files(root):
        r = rows.get(engine.video_key(rel, root)) or {}
        if r.get('rejected') or r.get('superseded'):
            continue                        # deleted in the annotator (Publish removes it from the cluster)
        if config.HIDE_ANNOTATED and not show_annotated and engine.is_annotated(rel, r or None):
            hidden += 1
            continue
        folder, name = rel.rsplit('/', 1) if '/' in rel else ('', rel)
        st = r.get('status', 'new')
        j = jobs.get(r.get('id'))
        if st == 'ready' and not os.path.isdir(engine.frames_dir(r['id'])):
            st = 'new'
        meta = engine.mad_row(rel, root)
        row = {'key': rel, 'folder': folder, 'name': name, 'id': r.get('id'), 'status': st,
               'frames': r.get('frames') or (meta or {}).get('length_'), 'accepted': r.get('accepted', 0),
               'objects': r.get('objects', 0), 'extract': engine.public_job(j) if j else None,
               'action': r.get('action') or ((meta or {}).get('category') or '').strip(),
               'old': bool(meta and mad._clean(meta.get('annotation_path'))), 'in_db': meta is not None}
        if src and rel in segs:             # a workflow segment: its row, and whether its clip is cut yet
            s, wrel = segs[rel]
            info = drive.file_info(src, wrel) or {}
            dl = engine.download_state(rel, root)
            row.update(folder=wrel, name=f"#{s['index']} {s['action']} · {s['component'] or 'no component'}",
                       action=s['action'], frames=r.get('frames') or s['end_f'] - s['start_f'] + 1,
                       segment=seg_public(s))
            row['drive'] = {'here': os.path.isfile(os.path.join(root, *rel.split('/'))),
                            'video_here': drive.here(src, wrel), 'mb': round(max(0, info.get('size', 0)) / 2 ** 20),
                            'download': engine.public_job(dl) if dl else None}
        out.append(row)
    return out, hidden


def seg_public(s):
    """A segment's sheet row as the page shows it."""
    return {k: s.get(k) for k in ('uid', 'index', 'action', 'tool', 'component', 'hands', 'start_s', 'end_s',
                                  'start_f', 'end_f', 'notes', 'group')}


@app.get('/api/videos')
def videos(prefetch: bool = False, annotated: bool = False):
    resume = engine.resume_video()
    if prefetch:
        engine.prefetch(start=resume)     # the video "Continue" opens, then the ones after it
    rows, hidden = video_rows(annotated)
    src = drive.for_root(engine.video_root())
    extra = {}
    if src:                 # workflow videos the sheet has no rows for yet, and rows that can't be cut
        extra = {'unsegmented': [{'key': rel, 'mb': round(max(0, (drive.file_info(src, rel) or {}).get('size', 0)) / 2 ** 20)}
                                 for rel in segments.unsegmented(src)],
                 'problems': segments.problems(src)}
    return {**extra, 'folder': folder_info(), 'videos': rows, 'hidden': hidden, 'resume': resume,
            'unpublished': len(publish.pending()), 'deleting': len(publish.deletions()), 'finished': len(annotated_rows()),
            'publish': publish.enabled()}


def cluster_state(r):
    if r['published'] is None:
        return 'local'                      # finished here, never published
    return 'changed' if r['updated'] > r['published'] else 'published'


def annotated_rows():
    """Every annotated video: those of the current folder finished in this annotator (newest first, source
    'web': opened with their masks for checking and correcting), then every other row of the metadata DB with
    an annotation_path (source 'db': the old scheme, or published from another folder; viewed, not edited)."""
    root = engine.video_root()
    src = drive.for_root(root)
    rows = engine.video_rows_by_key()
    out = []
    if src:
        return drive_annotated(src, rows) + old_annotated(rows, out)
    for rel in engine.list_video_files(root):
        r = rows.get(engine.video_key(rel, root))
        if not (r and r['status'] in ('done', 'saving')) or r['rejected']:
            continue
        folder, name = rel.rsplit('/', 1) if '/' in rel else ('', rel)
        a = {'source': 'web', 'key': rel, 'folder': folder, 'name': name, 'id': r['id'], 'db_id': r['db_id'],
             'status': r['status'], 'action': r['action'] or '', 'frames': r['frames'],
             'objects': r['objects'], 'accepted': r['accepted'], 'finished': r['updated'],
             'edited': r['edited'] if r['edited'] and r['edited'] > r['updated'] else None,
             'published': r['published'], 'published_path': r['published_path'],
             'imported': r['imported'], 'cluster': cluster_state(r)}
        out.append(a)
    out.sort(key=lambda a: -(a['edited'] or a['finished'] or 0))
    return out + old_annotated(rows, out)


def drive_annotated(src, rows):
    """Finished workflow segments of a Drive folder (newest first), with their upload state, and whether their row in
    the sheet changed since (labels_changed) or is gone. A segment whose range was edited (superseded) is left out."""
    prefix = db.norm(os.path.join(src['root'], config.SEGMENT_DIR)) + os.sep
    cur = segments.by_uid(src)
    out = []
    for key, r in rows.items():
        if not key.startswith(prefix) or r['status'] not in ('done', 'saving') or r['rejected'] or r['superseded']:
            continue
        stored = json.loads(r['segment'] or '{}')
        if not stored:
            continue
        s, wrel = cur.get(stored['uid'].lower(), (None, None))
        row = s or stored
        wrel = wrel or stored.get('workflow_rel') or ''
        up = engine.upload_job(r['id'])
        a = {'source': 'web', 'key': engine.video_rel(r), 'folder': wrel, 'id': r['id'], 'db_id': None,
             'name': f"#{row['index']} {row['action']} · {row['component'] or 'no component'}",
             'status': r['status'], 'action': r['action'] or '', 'frames': r['frames'], 'objects': r['objects'],
             'accepted': r['accepted'], 'finished': r['updated'],
             'edited': r['edited'] if r['edited'] and r['edited'] > r['updated'] else None,
             'published': None, 'published_path': None, 'imported': None, 'segment': seg_public(row),
             'cluster': ('drive_up' if up else 'drive' if r['drive_up'] and r['drive_up'] >= r['updated']
                         else 'drive_err' if r['drive_err'] else 'drive_wait'),
             'upload': engine.public_job(up) if up else None, 'drive_err': r['drive_err'],
             'drive_dest': f"{config.SEGMENT_DEST_NAME}/{r['drive_dest'] or segments.dest_rel(row, wrel)}",
             'gone': s is None,
             'labels_changed': s is not None and any(s.get(k) != stored.get(k)
                                                     for k in ('action', 'tool', 'component', 'hands'))}
        out.append(a)
    out.sort(key=lambda a: -(a['edited'] or a['finished'] or 0))
    return out


def old_annotated(rows, out):
    """Every other row of the metadata DB with an annotation_path (viewed or checked, from the cluster)."""
    here = {a['db_id'] for a in out if a['db_id'] is not None}
    here |= {r['db_id'] for r in rows.values() if r['rejected'] and r['db_id'] is not None}     # deleted here
    old = []
    for m in mad.annotated_rows():
        if m['id'] in here:
            continue
        vp = (m.get('video_path') or '').replace('\\', '/')
        parts = vp.split('/')
        folder, name = (parts[-2] if len(parts) >= 2 else ''), parts[-1]
        old.append({'source': 'db', 'key': f"db:{m['id']}", 'folder': folder, 'name': name, 'db_id': m['id'],
                    'status': 'db', 'cluster': 'db', 'action': mad._clean(m.get('category')),
                    'tool': mad._clean(m.get('tool')), 'device': mad._clean(m.get('device')),
                    'component': mad._clean(m.get('component')), 'hands': m.get('hands'),
                    'frames': m.get('length_'), 'annotation_path': mad._clean(m.get('annotation_path'))})
    old.sort(key=lambda a: (engine.natural_key(a['folder']), engine.natural_key(a['name'])))
    return old


@app.get('/api/annotated')
def annotated():
    return {'folder': folder_info(), 'videos': annotated_rows(), 'unpublished': len(publish.pending()),
            'deleting': len(publish.deletions()), 'publish': publish.enabled()}


# ---------------------------------------------------------------- deleting a video (corrupted, not egocentric)
class DeleteBody(BaseModel):
    reason: str = ''


@app.post('/api/v/{vid}/delete')
def delete_video(vid: int, b: DeleteBody):
    """Delete a video: hidden here at once (and never offered again); the next Publish removes its row from the
    metadata DB (backed up first) and then deletes the file from the cluster. A video outside the MAD dataset
    has nothing on the cluster: it is only hidden. Undone with /undelete until Publish has removed the row."""
    v = video_or_404(vid)
    if busy(vid):
        raise HTTPException(409, 'Wait for the running job to finish.')
    if any(j['kind'] == 'publish' and j['state'] in ('queued', 'running') for j in publish_jobs()):
        raise HTTPException(409, 'A publish is running: delete the video when it is done.')
    if not v['rejected']:
        now = time.time()
        local = None if engine.in_dataset(v) else now
        db.conn().execute('UPDATE videos SET rejected=?, reject_reason=?, reject_db=?, reject_files=? WHERE id=?',
                          (now, b.reason.strip()[:200], local, local, vid))
        db.event(vid, 'delete', reason=b.reason.strip()[:200], cluster=local is None)
    return {'deleted': True, 'cluster': engine.in_dataset(v), 'pending': len(publish.deletions())}


@app.post('/api/v/{vid}/upload')
def upload_video(vid: int):
    """Upload a finished Google Drive video's annotation again (after a failed upload)."""
    v = video_or_404(vid)
    if not engine.in_drive(v) or v['status'] != 'done':
        raise HTTPException(400, 'Only a finished video from Google Drive is uploaded there.')
    return engine.public_job(engine.queue_upload(vid))


@app.post('/api/v/{vid}/undelete')
def undelete_video(vid: int):
    v = video_or_404(vid)
    if v['rejected'] and v['reject_db'] and engine.in_dataset(v):
        raise HTTPException(409, 'Publish already removed this video from the metadata DB; it cannot be brought back here.')
    if any(j['kind'] == 'publish' and j['state'] in ('queued', 'running') for j in publish_jobs()):
        raise HTTPException(409, 'A publish is running: try again when it is done.')
    db.conn().execute('UPDATE videos SET rejected=NULL, reject_reason=NULL, reject_db=NULL, reject_files=NULL WHERE id=?', (vid,))
    db.event(vid, 'undelete')
    return {'deleted': False, 'pending': len(publish.deletions())}


# ---------------------------------------------------------------- annotations already in the DB (view only)
def _old(fn, *a):
    try:
        return fn(*a)
    except oldann.OldAnnError as e:
        raise HTTPException(404, str(e))


@app.get('/api/old/{db_id}')
def old_info(db_id: int):
    """A DB-annotated video for the viewer (the first call downloads its annotations and frames)."""
    return _old(oldann.info, db_id)


@app.post('/api/old/{db_id}/import')
def old_import(db_id: int):
    """Load the annotation in as masks so Check opens it like a video finished here (first time: downloads its
    annotations.json; the video's frames are extracted when it is opened)."""
    try:
        return oldann.import_video(db_id)
    except oldann.OldAnnError as e:
        raise HTTPException(400, str(e))


@app.get('/api/old/{db_id}/frame.jpg')
def old_frame(db_id: int, i: int, w: int = 960):
    b = _old(oldann.frame, db_id, i, max(160, min(w, 1920)))
    if b is None:
        raise HTTPException(404)
    return Response(b, media_type='image/jpeg', headers={'Cache-Control': 'max-age=3600'})


@app.get('/api/old/{db_id}/thumbs.jpg')
def old_thumbs(db_id: int, w: int = 320):
    """Three frames of the video with their polygons, side by side (the annotated list)."""
    b = _old(oldann.strip, db_id, max(80, min(w, 960)))
    if b is None:
        raise HTTPException(404)
    return Response(b, media_type='image/jpeg', headers={'Cache-Control': 'max-age=86400'})


# ---------------------------------------------------------------- publish to the cluster
@app.get('/api/publish/preview')
def publish_preview():
    """What Publish would do, checked against the cluster (reads only: nothing is written there)."""
    try:
        return publish.preview()
    except (publish.PublishError, OSError, subprocess.SubprocessError) as e:
        raise HTTPException(502, f'Could not reach the cluster: {e}')


class PublishBody(BaseModel):
    ids: List[int]
    labels: bool = True       # also write the annotation's labels (action, tool, device, component, hands) to the DB


def publish_jobs():
    return sorted((j for j in engine.JOBS.values() if j['kind'] == 'publish'), key=lambda j: j['t0'])


@app.post('/api/publish')
def publish_run(b: PublishBody):
    if any(j['state'] in ('queued', 'running') for j in publish_jobs()):
        raise HTTPException(409, 'A publish is already running.')
    # its own worker thread: a long publish never holds up propagation, Finish or frame extraction
    j = engine.start_job('publish', 0, publish.run, b.ids, b.labels, executor=publish.EXECUTOR)
    j['ids'] = list(b.ids)
    return engine.public_job(j)


@app.get('/api/publish/job')
def publish_job():
    """The latest publish of this server run (running or finished), so every page can show it."""
    js = publish_jobs()
    return engine.public_job(js[-1]) if js else None


@app.get('/api/next')
def next_video(after: str = ''):
    """The next unfinished video after `after` in folder order, with how far its frame extraction is."""
    key = engine.next_video(after)
    return engine.video_progress(key) if key else {'key': None}


class OpenBody(BaseModel):
    key: str
    model: Optional[str] = None       # chosen on the home page; used by a video not segmented yet


@app.post('/api/open')
def open_video(b: OpenBody):
    if drive.for_root(engine.video_root()) and b.key not in engine.list_video_files():
        # Google Drive: only the sheet's segments open (and segments annotated here before, e.g. a range since
        # edited, to look at their work); whole workflow videos are not annotated
        old = engine.find_video(b.key)
        if not (old and old['segment']):
            raise HTTPException(404, 'This segment is not in the sheet any more (or its range was changed): '
                                     'go back to the list.')
    if engine.needs_prepare(b.key):
        # A Google Drive segment not cut yet: the page follows its download and cut, then opens it again
        if b.key not in engine.list_video_files():
            raise HTTPException(404, 'This segment is not in the sheet any more (or its range was changed): '
                                'go back to the list.')
        try:
            j = engine.prepare_job(b.key)
        except FileNotFoundError:
            raise HTTPException(404, 'This segment is not in the sheet any more: go back to the list.')
        if j:
            engine.prefetch(after=b.key)
            return {'download': engine.public_job(j)}
    try:
        v = engine.get_or_create_video(b.key)
    except FileNotFoundError:
        raise HTTPException(404, 'Video not found in the current folder')
    except RuntimeError as e:
        raise HTTPException(400, str(e))
    v = engine.link_metadata(v)
    v = engine.take_seg_model(v, b.model)
    engine.prefill_objects(v)
    if v['segment']:                      # a workflow segment: follow label edits made in the sheet since
        seg, _ = engine.segment_of(b.key)
        if seg:
            segments.sync_labels(v, seg)
        v = db.one('SELECT * FROM videos WHERE id=?', v['id'])
    job = None
    if not engine.frames_ready(v):
        job = engine.start_job('extract', v['id'], engine.extract_frames, v['id'])
    else:
        ENGINE.preload(v['id'])
    engine.prefetch(after=b.key)          # get the next videos ready while this one is annotated
    db.event(v['id'], 'open')
    v = dict(v, drive=engine.in_drive(v), segment=engine.segment_info(v))
    return {'video': v,'job': engine.public_job(job) if job else None, 'next': engine.next_video(b.key)}


@app.get('/api/jobs/{jid}')
def job(jid: str):
    j = engine.JOBS.get(jid)
    if j:
        return engine.public_job(j)
    # A job from before a server restart: answer from the jobs table (running jobs are kept in memory only).
    r = db.one('SELECT * FROM jobs WHERE id=?', jid)
    if not r:
        raise HTTPException(404, 'Unknown job')
    res = json.loads(r['result']) if r['result'] else None
    if r['state'] == 'done':
        state, err = 'done', None
    elif r['state'] == 'error':
        state, err = 'error', (res or {}).get('error')
    else:
        state, err, res = 'error', 'it was interrupted when the server stopped', None
    return {'id': r['id'], 'kind': r['kind'], 'video_id': r['video_id'], 'state': state, 'done': 1, 'total': 1,
            'phase': '', 'cursor': None, 'result': res if state == 'done' else None, 'error': err, 'elapsed': 0}


# ---------------------------------------------------------------- state
def tracks(vid, n, objs=None):
    out = {}
    q = 'SELECT obj_id, frame, score, area, bbox, polys, flags FROM masks WHERE video_id=?'
    for r in db.all_(q, vid):
        if objs is not None and r['obj_id'] not in objs:
            continue
        t = out.setdefault(str(r['obj_id']), [None] * n)
        if r['frame'] < n:
            t[r['frame']] = db.mask_row_to_entry(r)
    return out


def prompts(vid):
    return [{'o': p['obj_id'], 'frame': p['frame'], 'points': json.loads(p['points']), 'labels': json.loads(p['labels']),
             'box': json.loads(p['box']) if p['box'] else None} for p in db.all_('SELECT * FROM prompts WHERE video_id=?', vid)
            if p['points'] != '[]' or p['box']]       # a loaded-in mask kept for SAM2 without clicks shows no points


def objects(vid):
    return db.all_('SELECT id, cls, name, color, hidden, dirty_from FROM objects WHERE video_id=? AND deleted=0 ORDER BY id', vid)


@app.get('/api/v/{vid}/state')
def state(vid: int):
    v = video_or_404(vid)
    v = dict(v, segment=engine.segment_info(v))
    return {'video': v, 'objects': objects(vid), 'prompts': prompts(vid), 'tracks': tracks(vid, v['frames']),
            'issues': engine.issues_for(vid),
            'accepted': [r['frame'] for r in db.all_('SELECT frame FROM reviews WHERE video_id=?', vid)],
            'meta': mad.summary(mad.row_for(engine.video_rel(v))), 'actions': mad.actions(),
            'classes': engine.class_lists(), 'jobs': engine.running_jobs(vid),
            'model': ENGINE.model_status(engine.seg_model(v)), 'models': config.SEG_MODELS}


@app.get('/api/v/{vid}/tracks')
def get_tracks(vid: int, objs: str = ''):
    v = video_or_404(vid)
    sel = {int(x) for x in objs.split(',') if x.strip()} or None
    return {'tracks': tracks(vid, v['frames'], sel), 'issues': engine.issues_for(vid), 'objects': objects(vid),
            'accepted': [r['frame'] for r in db.all_('SELECT frame FROM reviews WHERE video_id=?', vid)]}


class VideoPatch(BaseModel):
    action: Optional[str] = None


@app.patch('/api/v/{vid}')
def patch_video(vid: int, b: VideoPatch):
    """The clip's action label (e.g. "Screw in"), one per video."""
    video_or_404(vid)
    if b.action is not None:
        a = b.action.strip()
        db.conn().execute('UPDATE videos SET action=? WHERE id=?', (a or None, vid))
        db.event(vid, 'action', action=a)
        changed(vid)
    return {'action': db.one('SELECT action FROM videos WHERE id=?', vid)['action']}


# ---------------------------------------------------------------- objects
class NewObject(BaseModel):
    cls: str
    name: Optional[str] = ''


@app.post('/api/v/{vid}/objects')
def new_object(vid: int, b: NewObject):
    video_or_404(vid)
    if b.cls not in config.OBJECT_KINDS:
        raise HTTPException(400, 'cls must be one of ' + ', '.join(config.OBJECT_KINDS))
    with db.tx() as c:
        oid = (c.execute('SELECT MAX(id) FROM objects WHERE video_id=?', (vid,)).fetchone()[0] or 0) + 1   # ids are never reused
        col = config.PALETTE[(oid - 1) % len(config.PALETTE)]
        c.execute('INSERT INTO objects(video_id, id, cls, name, color, created) VALUES(?,?,?,?,?,?)',
                  (vid, oid, b.cls, (b.name or '').strip(), col, time.time()))
    db.event(vid, 'object_new', obj=oid, cls=b.cls)
    changed(vid)
    return db.one('SELECT id, cls, name, color, hidden, dirty_from FROM objects WHERE video_id=? AND id=?', vid, oid)


class PatchObject(BaseModel):
    name: Optional[str] = None
    hidden: Optional[bool] = None
    deleted: Optional[bool] = None


@app.patch('/api/v/{vid}/objects/{oid}')
def patch_object(vid: int, oid: int, b: PatchObject):
    o = object_or_404(vid, oid)
    if b.deleted is not None and busy(vid):
        raise HTTPException(409, 'Wait for the running job to finish.')
    if b.name is not None:
        db.conn().execute('UPDATE objects SET name=? WHERE video_id=? AND id=?', (b.name.strip(), vid, oid))
        db.event(vid, 'rename', obj=oid, name=b.name.strip())
    if b.hidden is not None:
        db.conn().execute('UPDATE objects SET hidden=? WHERE video_id=? AND id=?', (int(b.hidden), vid, oid))
    if b.deleted is True and not o['deleted']:
        ENGINE.remove_object(vid, oid)
        db.conn().execute('UPDATE objects SET deleted=1 WHERE video_id=? AND id=?', (vid, oid))
        db.event(vid, 'object_delete', obj=oid)
    if b.deleted is False and o['deleted']:
        # undo of a delete: give SAM2 the object's prompts again
        db.conn().execute('UPDATE objects SET deleted=0 WHERE video_id=? AND id=?', (vid, oid))
        for p in db.all_('SELECT * FROM prompts WHERE video_id=? AND obj_id=?', vid, oid):
            ENGINE.set_prompt(vid, oid, p['frame'], json.loads(p['points']), json.loads(p['labels']),
                              json.loads(p['box']) if p['box'] else None)
    if b.name is not None or b.deleted is not None:
        changed(vid)
    return db.one('SELECT id, cls, name, color, hidden, dirty_from FROM objects WHERE video_id=? AND id=?', vid, oid)


# ---------------------------------------------------------------- prompts and propagation
class PromptBody(BaseModel):
    obj: int
    frame: int
    points: List[List[float]] = []
    labels: List[int] = []
    box: Optional[List[float]] = None


@app.put('/api/v/{vid}/prompts')
def put_prompt(vid: int, b: PromptBody):
    v = video_or_404(vid)
    o = object_or_404(vid, b.obj)
    if o['deleted']:
        raise HTTPException(409, 'Object was deleted')
    if busy(vid):
        raise HTTPException(409, 'Wait for the running job to finish.')
    if not 0 <= b.frame < v['frames']:
        raise HTTPException(400, 'Frame out of range')
    if len(b.points) != len(b.labels) or any(len(p) != 2 for p in b.points) or any(l not in (0, 1) for l in b.labels):
        raise HTTPException(400, 'Each point needs x, y and a label of 1 (include) or 0 (exclude)')
    if b.box is not None and len(b.box) != 4:
        raise HTTPException(400, 'Box is [x1, y1, x2, y2]')
    clamp = lambda x, hi: int(round(min(max(x, 0), hi - 1)))
    pts = [[clamp(x, v['work_w']), clamp(y, v['work_h'])] for x, y in b.points]
    box = None
    if b.box:
        x1, y1, x2, y2 = b.box
        box = [clamp(min(x1, x2), v['work_w']), clamp(min(y1, y2), v['work_h']), clamp(max(x1, x2), v['work_w']), clamp(max(y1, y2), v['work_h'])]
    ms = ENGINE.set_prompt(vid, b.obj, b.frame, pts, list(b.labels), box)
    changed(vid)
    ent = {}
    for f in (b.frame, b.frame + 1):
        r = db.one('SELECT * FROM masks WHERE video_id=? AND obj_id=? AND frame=?', vid, b.obj, f)
        ent[str(f)] = db.mask_row_to_entry(r) if r else None
    dirty = db.one('SELECT dirty_from FROM objects WHERE video_id=? AND id=?', vid, b.obj)['dirty_from']
    return {'entries': ent, 'ms': round(ms, 1), 'dirty_from': dirty, 'issues': engine.issues_for(vid)}


class ModelBody(BaseModel):
    model: str


@app.put('/api/v/{vid}/model')
def set_model(vid: int, b: ModelBody):
    """Segment this video with the other model from now on (engine.switch_seg_model)."""
    video_or_404(vid)
    if b.model not in config.SEG_MODELS:
        raise HTTPException(400, 'model must be one of ' + ', '.join(config.SEG_MODELS))
    if busy(vid):
        raise HTTPException(409, 'Wait for the running job to finish.')
    ch = engine.switch_seg_model(vid, b.model)
    if ch:
        changed(vid)
        ENGINE.preload(vid)                 # load the model and the video into it while the annotator reads the note
    return {'changed': ch, 'model': b.model}


class PropBody(BaseModel):
    direction: str = 'both'


@app.post('/api/v/{vid}/propagate')
def propagate(vid: int, b: PropBody):
    video_or_404(vid)
    if b.direction not in ('both', 'forward'):
        raise HTTPException(400, 'direction is both or forward')
    if any(j['kind'] == 'finish' for j in engine.running_jobs(vid)):
        raise HTTPException(409, 'Export is running.')
    j = engine.start_job('propagate', vid, ENGINE.propagate, vid, b.direction)
    changed(vid)
    return engine.public_job(j)


class RevertBody(BaseModel):
    job: str


@app.post('/api/v/{vid}/revert')
def revert(vid: int, b: RevertBody):
    if busy(vid):
        raise HTTPException(409, 'Wait for the running job to finish.')
    try:
        r = engine.revert_job(vid, b.job)
        changed(vid)
        return r
    except ValueError as e:
        raise HTTPException(409, str(e))


# ---------------------------------------------------------------- review
class ReviewBody(BaseModel):
    frames: List[int]
    accepted: bool


@app.put('/api/v/{vid}/reviews')
def reviews(vid: int, b: ReviewBody):
    v = video_or_404(vid)
    fs = [f for f in b.frames if 0 <= f < v['frames']]
    with db.tx() as c:
        if b.accepted:
            c.executemany('INSERT OR IGNORE INTO reviews VALUES(?,?,?)', [(vid, f, time.time()) for f in fs])
        else:
            c.executemany('DELETE FROM reviews WHERE video_id=? AND frame=?', [(vid, f) for f in fs])
    db.event(vid, 'accept' if b.accepted else 'unaccept', n=len(fs))
    return {'ok': True}


class DismissBody(BaseModel):
    obj: int
    frm: int
    to: int
    on: bool


@app.put('/api/v/{vid}/dismissals')
def dismissals(vid: int, b: DismissBody):
    video_or_404(vid)
    rows = [(vid, b.obj, f) for f in range(b.frm, b.to + 1)]
    with db.tx() as c:
        if b.on:
            c.executemany('INSERT OR IGNORE INTO dismissals VALUES(?,?,?)', rows)
        else:
            c.executemany('DELETE FROM dismissals WHERE video_id=? AND obj_id=? AND frame=?', rows)
    db.event(vid, 'dismiss' if b.on else 'restore', obj=b.obj, frm=b.frm, to=b.to)
    return {'issues': engine.issues_for(vid)}


# ---------------------------------------------------------------- export
@app.get('/api/v/{vid}/coco')
def coco_frame(vid: int, frame: int, short: bool = True):
    video_or_404(vid)
    return engine.coco(vid, frames={frame}, short=short)


@app.get('/api/v/{vid}/export.json')
def export_json(vid: int, fmt: str = 'polygon'):
    v = video_or_404(vid)
    data = engine.coco(vid, fmt='rle' if fmt == 'rle' else 'polygon')
    name = os.path.splitext(v['name'])[0] + '_annotations.json'
    return JSONResponse(data, headers={'Content-Disposition': f'attachment; filename="{name}"'})


class FinishBody(BaseModel):
    fmt: str = 'polygon'
    vis: bool = False      # also write vis/ (frames with the masks drawn) for this video
    accept_rest: bool = False   # the annotator confirmed: accept the frames not accepted yet, then finish


@app.post('/api/v/{vid}/finish')
def finish(vid: int, b: FinishBody):
    v = video_or_404(vid)
    if busy(vid):
        raise HTTPException(409, 'Wait for the running job to finish.')
    if any(j['state'] in ('queued', 'running') and vid in j.get('ids', ()) for j in publish_jobs()):
        raise HTTPException(409, 'This video is being published to the cluster right now. Finish it again when the '
                                 'publish is done (the indicator at the top right).')
    acc = db.one('SELECT COUNT(*) AS n FROM reviews WHERE video_id=?', vid)['n']
    unnamed = [o['id'] for o in objects(vid) if not (o['name'] or '').strip()]
    dirty = [o['id'] for o in objects(vid) if o['dirty_from'] is not None]
    problems = []
    if v['superseded']:
        problems.append("the sheet changed this segment's range since it was cut: annotate the new range from the list")
    if not (v['action'] or '').strip():
        problems.append('the clip has no action label')
    # An object with no mask on any frame (e.g. a nail named in the metadata but not segmented) does not block:
    # it is kept as a label in the export's info (annotated: false) and so in the DB columns on Publish.
    if acc < v['frames'] and not b.accept_rest:
        problems.append(f'{v["frames"] - acc} frames are not accepted yet')
    if unnamed:
        problems.append(f'object {", ".join(map(str, unnamed))} has no class name')
    if dirty:
        problems.append(f'object {", ".join(map(str, dirty))} has points that were not propagated')
    if problems:
        raise HTTPException(409, 'Cannot finish: ' + '; '.join(problems) + '.')
    if acc < v['frames']:              # only reached with accept_rest, and only when nothing else blocks
        with db.tx() as c:
            c.executemany('INSERT OR IGNORE INTO reviews VALUES(?,?,?)', [(vid, f, time.time()) for f in range(v['frames'])])
        db.event(vid, 'accept', n=v['frames'] - acc, on_finish=True)
    # Checks passed: the files are written in the background and the browser moves on to the next video now.
    # 'saving' hides the video like a finished one; it becomes 'done' when written, or 'ready' again on failure.
    was_done = v['status'] == 'done'       # a finished video that was checked and corrected
    if was_done:
        db.conn().execute("UPDATE videos SET status='saving' WHERE id=?", (vid,))
    else:
        db.conn().execute("UPDATE videos SET status='saving', updated=? WHERE id=?", (time.time(), vid))
    j = engine.start_job('finish', vid, engine.finish, vid, 'rle' if b.fmt == 'rle' else 'polygon', b.vis, was_done)
    return engine.public_job(j)
