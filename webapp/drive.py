"""Google Drive folders as video sources.

A Drive folder link pasted as the video folder (`https://drive.google.com/drive/folders/<id>`) becomes a source:
* its videos are listed with rclone (subfolders included: one per recorder), and the list is kept in the settings
  table and refreshed in the background every DRIVE_LIST_TTL seconds;
* a video is downloaded, when it is opened or fetched ahead, to <DRIVE_DIR>/videos/<name>_<id>/<path in the folder>,
  and checked against Drive's size and MD5. That local folder is the annotator's video folder, so everything else
  (keys, frames, Finish) works as for a folder on disk;
* the videos are whole workflows: they are annotated segment by segment, from the segments sheet (sheet.py,
  segments.py), and a finished segment is uploaded to config.SEGMENT_DEST_ID (Workflows/Annotations).

rclone talks to Drive with a Google login made once (see README): remote DRIVE_REMOTE in DRIVE_CONF. The folder is
reached by id (`gdrive,root_folder_id=<id>:`), so it need not be in that account's My Drive, but the account needs
edit access to it for the upload.
"""
import glob
import hashlib
import html
import json
import os
import re
import subprocess
import threading
import time
import urllib.request

from . import config, db

_NO_WINDOW = getattr(subprocess, 'CREATE_NO_WINDOW', 0)
_FOLDER_RE = re.compile(r'drive\.google\.com/(?:drive/(?:u/\d+/)?(?:mobile/)?folders/|open\?id=|embeddedfolderview\?id=)([A-Za-z0-9_-]{10,})')
_FILE_RE = re.compile(r'drive\.google\.com/(?:file/d/|uc\?(?:.*&)?id=)([A-Za-z0-9_-]{10,})')


class DriveError(Exception):
    pass


# ---------------------------------------------------------------- links and login
def is_link(s):
    return 'drive.google.com' in (s or '')


def folder_id(link):
    m = _FOLDER_RE.search(link or '')
    if m:
        return m.group(1)
    if _FILE_RE.search(link or ''):
        raise DriveError('This is a link to one file. Paste the link of the Drive folder that holds the videos '
                         '(in Drive: right-click the folder → Share → Copy link).')
    raise DriveError('Not a Google Drive folder link (https://drive.google.com/drive/folders/...).')


def login_command():
    return f'"{config.RCLONE}" config create {config.DRIVE_REMOTE} drive scope=drive --config "{config.DRIVE_CONF}"'


def logged_in():
    try:
        with open(config.DRIVE_CONF, encoding='utf-8') as fh:
            text = fh.read()
    except OSError:
        return False
    sec = re.search(r'^\[' + re.escape(config.DRIVE_REMOTE) + r'\]\s*$(.*?)(?=^\[|\Z)', text, re.M | re.S)
    return bool(sec and re.search(r'^\s*token\s*=', sec.group(1), re.M))


def _remote(fid, rel=''):
    if _FAKE:            # tests: a local folder per "folder id" stands in for Drive
        return f'{_FAKE}/{fid}/{rel}'.rstrip('/')
    return f'{config.DRIVE_REMOTE},root_folder_id={fid}:{rel}'


_FAKE = os.environ.get('ANNOT_DRIVE_FAKE_ROOT', '').replace('\\', '/').rstrip('/')


def _rc(args, timeout=900):
    """Run rclone with the Drive login; stdout, or DriveError with rclone's last error line."""
    if not logged_in():
        raise DriveError('The annotator is not signed in to Google Drive yet. On the annotator PC, run once:  '
                         + login_command())
    try:
        p = subprocess.run([config.RCLONE, '--config', config.DRIVE_CONF] + args, capture_output=True, text=True,
                           encoding='utf-8', errors='replace', timeout=timeout, creationflags=_NO_WINDOW)
    except subprocess.TimeoutExpired:
        raise DriveError(f'rclone {args[0]} took longer than {timeout} s')
    if p.returncode:
        raise DriveError(_last_error(p.stderr) or f'rclone {args[0]} failed ({p.returncode})')
    return p.stdout


def _last_error(stderr):
    lines = [ln.strip() for ln in (stderr or '').splitlines() if ln.strip()]
    errs = [ln for ln in lines if 'ERROR' in ln or 'Failed' in ln or 'error' in ln.lower()]
    return (errs or lines or [''])[-1][-400:]


# ---------------------------------------------------------------- sources
_LOCK = threading.Lock()
_REFRESHING = set()


_CACHE = None          # the sources, read once from the settings table (only this process writes them)


def _sources():
    global _CACHE
    if _CACHE is None:
        try:
            _CACHE = json.loads(db.setting('drive_sources') or '{}')
        except ValueError:
            _CACHE = {}
    return _CACHE


def _save(src):
    global _CACHE
    with _LOCK:
        s = dict(_sources())
        s[src['id']] = src
        db.set_setting('drive_sources', json.dumps(s))
        _CACHE = s


def _safe(name):
    return re.sub(r'[^\w.-]+', '_', name, flags=re.UNICODE).strip('._')[:60] or 'drive'


def _folder_name(fid):
    """The folder's name from its public page (only for naming the local folder; the id if it can't be read)."""
    try:
        req = urllib.request.Request(f'https://drive.google.com/embeddedfolderview?id={fid}',
                                     headers={'User-Agent': 'Mozilla/5.0'})
        with urllib.request.urlopen(req, timeout=15) as r:
            m = re.search(r'<title>([^<]*)</title>', r.read(200000).decode('utf-8', 'replace'))
        name = html.unescape(m.group(1)).strip() if m else ''
        return name if name and name.lower() not in ('google drive', 'error') else ''
    except Exception:
        return ''


def _list(fid):
    """Videos under the Drive folder: [{rel, size, md5, id}], skipping the annotations folders written here."""
    out = json.loads(_rc(['lsjson', '-R', '--files-only', '--hash', '--fast-list', _remote(fid)]) or '[]')
    files, seen = [], set()
    for e in out:
        rel = e['Path'].replace('\\', '/')
        parts = rel.split('/')
        if any(p.lower() == config.DRIVE_ANN_FOLDER or p.startswith('.') for p in parts[:-1]):
            continue
        if not parts[-1].lower().endswith(config.VIDEO_EXTS) or parts[-1].startswith('.'):
            continue
        if rel.lower() in seen:            # Drive allows two files of one name in a folder: the first one is used
            continue
        seen.add(rel.lower())
        files.append({'rel': rel, 'size': e.get('Size', -1), 'md5': ((e.get('Hashes') or {}).get('md5') or '').lower(),
                      'id': e.get('ID')})
    return files


def add(link, sheet_link=''):
    """Make the Drive folder of `link` a source (listing it now) and return it. Its videos are annotated segment by
    segment from the segments sheet `sheet_link` (empty: the sheet used last, else config.SHEET_DEFAULT), read now."""
    from . import sheet                 # sheet.py uses this module
    try:
        sid = sheet.sheet_id(sheet_link) if (sheet_link or '').strip() else \
            (db.setting('last_sheet') or config.SHEET_DEFAULT)
    except sheet.SheetError as e:
        raise DriveError(str(e))
    if not sid:
        raise DriveError('Paste the link of the segments sheet (Google Sheets) for this Drive folder.')
    fid = folder_id(link)
    old = _sources().get(fid)
    try:
        files = _list(fid)
    except DriveError as e:
        s = str(e).lower()
        if 'not found' in s or 'notfound' in s or '404' in s or 'permission' in s or '403' in s:
            raise DriveError('The annotator server cannot open this Drive folder. Share the folder (Share → add '
                             'people) with the Google account the server is signed in with, as Editor, so it can '
                             f'also save the annotations there. ({e})')
        raise
    if not files:
        raise DriveError(f'No videos ({", ".join(config.VIDEO_EXTS)}) in this Drive folder or its subfolders. '
                         'Check that the link is the right folder and that the signed-in account can open it.')
    try:
        sheet.load(sid, fresh=True)
    except sheet.SheetError as e:
        raise DriveError(f'{e} (sheet {sid})')
    name = (old or {}).get('name') or _folder_name(fid) or f'drive_{fid[:8]}'
    root = (old or {}).get('root') or os.path.join(config.DRIVE_DIR, 'videos', f'{_safe(name)}_{fid[:8]}')
    os.makedirs(root, exist_ok=True)
    src = {'id': fid, 'name': name, 'link': f'https://drive.google.com/drive/folders/{fid}', 'root': root,
           'files': files, 'listed': time.time(), 'sheet': sid}
    _save(src)
    db.set_setting('last_sheet', sid)
    return src


def for_root(root):
    """The source whose local folder is `root`, or None (a folder on disk)."""
    if not root:
        return None
    n = db.norm(root)
    return next((s for s in _sources().values() if db.norm(s['root']) == n), None)


def for_key(key):
    """(source, rel) of a video key under a Drive source's local folder, or (None, None)."""
    n = db.norm(key)
    for s in _sources().values():
        r = db.norm(s['root'])
        if n.startswith(r + os.sep):
            rel = os.path.relpath(key, s['root']).replace(os.sep, '/')
            # the key is case-folded: take the Drive spelling
            hit = next((f['rel'] for f in s['files'] if f['rel'].lower() == rel.lower()), rel)
            return s, hit
    return None, None


def files(root):
    """Video paths of a source (as listed on Drive), relisted in the background when the list is old."""
    s = for_root(root)
    if not s:
        return []
    if time.time() - s.get('listed', 0) > config.DRIVE_LIST_TTL and s['id'] not in _REFRESHING:
        _REFRESHING.add(s['id'])

        def run():
            try:
                fresh = _list(s['id'])
                if fresh:
                    _save(dict(_sources().get(s['id']) or s, files=fresh, listed=time.time()))
            except Exception as e:      # offline, or the login expired: keep the old list
                print('Drive listing failed:', e)
            finally:
                _REFRESHING.discard(s['id'])
        threading.Thread(target=run, daemon=True).start()
    return [f['rel'] for f in s['files']]


def file_info(src, rel):
    return next((f for f in src['files'] if f['rel'] == rel), None)


def local_path(src, rel):
    return os.path.join(src['root'], *rel.split('/'))


def here(src, rel):
    return os.path.isfile(local_path(src, rel))


# ---------------------------------------------------------------- download and upload
def fetch(job, src, rel):
    """Download one video to its local path (a job: progress in MB), checked against Drive's size and MD5."""
    info = file_info(src, rel) or {}
    p = local_path(src, rel)
    if os.path.isfile(p):
        return {'path': p, 'cached': True}
    os.makedirs(os.path.dirname(p), exist_ok=True)
    for old in glob.glob(glob.escape(p) + '.*.part'):       # left by a server that stopped mid-download
        try:
            if time.time() - os.path.getmtime(old) > 3600:
                os.remove(old)
        except OSError:
            pass
    part = f'{p}.{os.getpid()}_{threading.get_ident()}.part'     # never shared by two downloads
    size = info.get('size', -1)
    job['total'] = max(1, round(size / 2 ** 20)) if size and size > 0 else 0
    last = None
    for attempt in range(3):
        job['phase'] = 'Downloading from Google Drive' if attempt == 0 else 'Downloading again'
        job['done'] = 0
        try:
            _fetch_once(job, src, rel, part, info)
            os.replace(part, p)
            return {'path': p, 'mb': round(os.path.getsize(p) / 2 ** 20)}
        except (DriveError, OSError) as e:
            last = e
            try:
                os.remove(part)
            except OSError:
                pass
            if not logged_in():
                break
            time.sleep(2 + 3 * attempt)
    raise DriveError(f'Download of {rel} failed: {last}')


def _fetch_once(job, src, rel, part, info):
    if not logged_in():
        raise DriveError('The annotator is not signed in to Google Drive yet. On the annotator PC, run once:  '
                         + login_command())
    proc = subprocess.Popen([config.RCLONE, '--config', config.DRIVE_CONF, 'cat', _remote(src['id'], rel)],
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, creationflags=_NO_WINDOW)
    err = []
    t = threading.Thread(target=lambda: err.append(proc.stderr.read().decode('utf-8', 'replace')), daemon=True)
    t.start()
    h, n = hashlib.md5(), 0
    try:
        with open(part, 'wb') as fh:
            while True:
                b = proc.stdout.read(1 << 20)
                if not b:
                    break
                fh.write(b)
                h.update(b)
                n += len(b)
                job['done'] = n // 2 ** 20
    finally:
        rc = proc.wait()
        t.join(5)
    if rc:
        raise DriveError(_last_error(''.join(err)) or f'rclone cat failed ({rc})')
    if info.get('size', -1) >= 0 and n != info['size']:
        raise DriveError(f'got {n} bytes, Drive lists {info["size"]}')
    if info.get('md5') and h.hexdigest() != info['md5']:
        raise DriveError('the downloaded file does not match Drive\'s MD5')


def purge(fid, rel):
    """Remove the folder <Drive folder fid>/<rel> (to Drive's trash); a folder that isn't there is not an error."""
    try:
        _rc(['purge', _remote(fid, rel)], timeout=300)
    except DriveError as e:
        if 'not found' not in str(e).lower() and "doesn't exist" not in str(e).lower() and 'no such' not in str(e).lower():
            raise


def upload_to(job, fid, dest, local_dir):
    """Make <Drive folder fid>/<dest>/ the same as local_dir (rclone sync: files left from an earlier Finish go to
    Drive's trash). Progress in files."""
    job['phase'] = 'Uploading to Google Drive'
    if not logged_in():
        raise DriveError('The annotator is not signed in to Google Drive yet. On the annotator PC, run once:  '
                         + login_command())
    proc = subprocess.Popen([config.RCLONE, '--config', config.DRIVE_CONF, 'sync', local_dir, _remote(fid, dest),
                             '--transfers', '8', '--checkers', '16', '--use-json-log', '--stats', '1s',
                             '--stats-log-level', 'NOTICE'],
                            stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, creationflags=_NO_WINDOW)
    errs = []
    for line in iter(proc.stderr.readline, b''):
        try:
            e = json.loads(line.decode('utf-8', 'replace'))
        except ValueError:
            continue
        st = e.get('stats')
        if st:
            job['total'] = st.get('totalTransfers') or job['total']
            job['done'] = st.get('transfers', job['done'])
        if e.get('level') == 'error':
            errs.append(e.get('msg', ''))
    rc = proc.wait()
    if rc:
        raise DriveError((errs or [f'rclone sync failed ({rc})'])[-1][-400:])
    return dest
