"""The segments sheet: workflow videos on Google Drive split into actions, one row per action.

The lab's Google Sheet (tab "Annotations") has one row per action segment of a workflow video: the video (Drive
file id and name), the action number, action, hands, tool, component and the segment's start and end. Columns are
found by their header, so the sheet can gain or reorder columns. The sheet is read as .xlsx (with the server's
Google login, or its public export link) and parsed with the standard library; the last good copy is kept in the
settings table, so a sheet that can't be read for a while doesn't empty the annotators' lists.

The seconds are what the student saw in the player; the frames are derived from them, floor(seconds x fps), which
is also how the sheet's own Start/End Frame columns were made.
"""
import collections
import glob
import json
import math
import os
import re
import shutil
import threading
import time
import urllib.request
import xml.etree.ElementTree as ET
import zipfile

from . import config, db, drive


class SheetError(Exception):
    pass


TAB = 'Annotations'
REQUIRED = ('Group', 'Video Name', 'Video ID', 'Action #', 'Action', 'Hands', 'Tool', 'Component', 'Start (s)',
            'End (s)', 'FPS', 'Action UID')
_NS = {'m': 'http://schemas.openxmlformats.org/spreadsheetml/2006/main',
       'r': 'http://schemas.openxmlformats.org/officeDocument/2006/relationships'}
_ID_RE = re.compile(r'docs\.google\.com/spreadsheets/(?:u/\d+/)?d/([A-Za-z0-9_-]{20,})')


def sheet_id(link):
    """The spreadsheet id of a Google Sheets link (or of a bare id)."""
    s = (link or '').strip()
    m = _ID_RE.search(s)
    if m:
        return m.group(1)
    if re.fullmatch(r'[A-Za-z0-9_-]{20,}', s):
        return s
    raise SheetError('Not a Google Sheets link (https://docs.google.com/spreadsheets/d/...).')


def link(sid):
    return f'https://docs.google.com/spreadsheets/d/{sid}/edit'


# ---------------------------------------------------------------- parsing
def _col(ref):
    n = 0
    for ch in re.match(r'[A-Z]+', ref).group():
        n = n * 26 + ord(ch) - 64
    return n - 1


def parse_xlsx(path):
    """{tab name: [{header: value or None}, ...]} of an .xlsx file (values as text, the first row as headers)."""
    try:
        z = zipfile.ZipFile(path)
        shared = []
        if 'xl/sharedStrings.xml' in z.namelist():
            for si in ET.fromstring(z.read('xl/sharedStrings.xml')).findall('m:si', _NS):
                shared.append(''.join(t.text or '' for t in si.iter('{%s}t' % _NS['m'])))
        wb = ET.fromstring(z.read('xl/workbook.xml'))
        target = {r.get('Id'): r.get('Target') for r in ET.fromstring(z.read('xl/_rels/workbook.xml.rels'))}
        out = {}
        for sh in wb.find('m:sheets', _NS):
            t = target[sh.get('{%s}id' % _NS['r'])]
            part = t.lstrip('/') if t.startswith('/') else 'xl/' + t
            rows = []
            for r in ET.fromstring(z.read(part)).iter('{%s}row' % _NS['m']):
                cells = {}
                for c in r.findall('m:c', _NS):
                    v, typ = c.find('m:v', _NS), c.get('t')
                    if typ == 'inlineStr':
                        val = ''.join(x.text or '' for x in c.iter('{%s}t' % _NS['m']))
                    elif v is None:
                        continue
                    elif typ == 's':
                        val = shared[int(v.text)]
                    else:
                        val = v.text
                    cells[_col(c.get('r'))] = val
                rows.append(cells)
            rows = [r for r in rows if any((v or '').strip() for v in r.values())]
            if not rows:
                out[sh.get('name')] = []
                continue
            head = {i: (h or '').strip() for i, h in rows[0].items() if (h or '').strip()}
            out[sh.get('name')] = [{h: (r.get(i) or '').strip() or None for i, h in head.items()} for r in rows[1:]]
        return out
    except (zipfile.BadZipFile, KeyError, ET.ParseError, OSError) as e:
        raise SheetError(f'The sheet could not be read as a spreadsheet ({type(e).__name__}: {e})')


def _num(v):
    try:
        f = float(v)
        return f if math.isfinite(f) else None
    except (TypeError, ValueError):
        return None


def _int(v):
    f = _num(v)
    return int(f) if f is not None else None


def segments(rows):
    """Normalized segments of the Annotations tab's rows. A row without an Action UID is dropped; a row that can't
    be cut (missing or inverted times) is kept with `problem` set, so the annotators can be told."""
    if rows:
        missing = [c for c in REQUIRED if c not in rows[0]]
        if missing:
            raise SheetError(f"The sheet's {TAB} tab has no column: {', '.join(missing)}")
    out = []
    for r in rows:
        uid = (r.get('Action UID') or '').strip()
        if not uid:
            continue
        fps = _num(r.get('FPS')) or 29.97
        start, end = _num(r.get('Start (s)')), _num(r.get('End (s)'))
        tool = (r.get('Tool') or '').strip()
        if tool.lower().startswith('none'):
            tool = ''
        s = {'uid': uid, 'group': (r.get('Group') or '').strip(), 'video_name': (r.get('Video Name') or '').strip(),
             'video_id': (r.get('Video ID') or '').strip(), 'index': _int(r.get('Action #')),
             'action': (r.get('Action') or '').strip(), 'hands': _int(r.get('Hands')), 'tool': tool,
             'component': (r.get('Component') or '').strip(), 'start_s': start, 'end_s': end, 'fps': fps,
             'start_f': None, 'end_f': None, 'sheet_start_f': _int(r.get('Start Frame')),
             'sheet_end_f': _int(r.get('End Frame')), 'notes': (r.get('Notes') or '').strip(), 'problem': None}
        if not re.fullmatch(r'[A-Za-z0-9_-]+', uid):        # it goes into file names and Drive folder names
            s['problem'] = 'Action UID may only have letters, digits, - and _'
        elif start is None or end is None:
            s['problem'] = 'Start or End is missing'
        elif end <= start:
            s['problem'] = 'End is not after Start'
        elif start < 0:
            s['problem'] = 'Start is negative'
        elif not s['video_id'] and not s['video_name']:
            s['problem'] = 'No video'
        elif s['index'] is None:
            s['problem'] = 'No action number'
        if s['problem'] is None:
            s['start_f'] = math.floor(start * fps + 1e-6)
            s['end_f'] = math.floor(end * fps + 1e-6)
            if (s['sheet_start_f'], s['sheet_end_f']) not in ((None, None), (s['start_f'], s['end_f'])):
                print(f"sheet: {uid} frames {s['sheet_start_f']}-{s['sheet_end_f']} in the sheet, "
                      f"{s['start_f']}-{s['end_f']} from its seconds (the seconds are used)")
        out.append(s)
    # A UID names one clip, one video and one Drive folder: rows sharing one (copy-pasted) are all problems
    seen = collections.Counter(s['uid'].lower() for s in out)
    for s in out:
        if seen[s['uid'].lower()] > 1:
            s['problem'], s['start_f'], s['end_f'] = 'Action UID used by another row', None, None
    return out


def _natural(rel):
    return [[(0, int(t), t) if t.isdigit() else (1, 0, t) for t in re.split(r'(\d+)', p.lower()) if t]
            for p in rel.split('/')]


def match(segs, files):
    """([(segment, workflow rel)] in video order then action number, [rels of listed videos with no segment]).
    A segment belongs to a listed video by Drive file id, or by file name when the listing has no ids."""
    by_id = {f['id']: f['rel'] for f in files if f.get('id')}
    by_name = {}
    for f in files:
        by_name.setdefault(f['rel'].rsplit('/', 1)[-1].lower(), f['rel'])
    pairs = []
    for s in segs:
        rel = by_id.get(s['video_id']) if by_id else None
        if rel is None and not by_id:
            rel = by_name.get(s['video_name'].lower())
        if rel is not None:
            pairs.append((s, rel))
    pairs.sort(key=lambda p: (_natural(p[1]), p[0]['index'] if p[0]['index'] is not None else 1 << 30, p[0]['uid']))
    used = {rel for _, rel in pairs}
    unseg = sorted((f['rel'] for f in files if f['rel'] not in used), key=_natural)
    return pairs, unseg


# ---------------------------------------------------------------- reading the sheet
def fetch_xlsx(sid):
    """A local .xlsx copy of the sheet: with the server's Google login (rclone), else its public export link."""
    if drive._FAKE:                     # tests: <fake root>/<sheet id>.xlsx
        p = os.path.join(drive._FAKE, f'{sid}.xlsx')
        if not os.path.isfile(p):
            raise SheetError(f'Sheet {sid} not found')
        return p
    out = os.path.join(config.DRIVE_DIR, 'sheets', sid)
    shutil.rmtree(out, ignore_errors=True)
    os.makedirs(out, exist_ok=True)
    err = None
    try:
        drive._rc(['backend', 'copyid', f'{config.DRIVE_REMOTE}:', sid, out + '/', '--drive-export-formats', 'xlsx'],
                  timeout=120)
        got = sorted(glob.glob(os.path.join(out, '*.xlsx')), key=os.path.getmtime)
        if got:
            return got[-1]
        err = 'rclone wrote no .xlsx'
    except drive.DriveError as e:
        err = str(e)
    p = os.path.join(out, 'public.xlsx')
    try:
        req = urllib.request.Request(f'https://docs.google.com/spreadsheets/d/{sid}/export?format=xlsx',
                                     headers={'User-Agent': 'Mozilla/5.0'})
        with urllib.request.urlopen(req, timeout=60) as r, open(p, 'wb') as fh:
            fh.write(r.read())
        with open(p, 'rb') as fh:
            if fh.read(2) == b'PK':
                return p
    except OSError as e:
        err = f'{err}; public link: {e}'
    raise SheetError('The segments sheet could not be read. Share it with the Google account the annotator server '
                     f'is signed in with (or "anyone with the link" as viewer). ({err})')


def read(sid):
    tabs = parse_xlsx(fetch_xlsx(sid))
    tab = next((t for t in tabs if t.strip().lower() == TAB.lower()), None)
    if tab is None:
        raise SheetError(f'The sheet has no "{TAB}" tab (it has: {", ".join(tabs)})')
    return segments(tabs[tab])


_CACHE = {}              # sheet id -> {'read': time, 'segments': [...], 'error': text or None}
_LOCK = threading.Lock()
_REFRESHING = set()


def _cached(sid):
    c = _CACHE.get(sid)
    if c is None:
        try:
            c = json.loads(db.setting(f'sheet:{sid}') or 'null')
        except ValueError:
            c = None
        if c:
            c.setdefault('error', None)
            _CACHE[sid] = c
    return c


def _refresh(sid):
    try:
        segs = read(sid)
    except SheetError as e:
        c = _cached(sid)
        if c:
            c['error'] = str(e)
        raise
    c = {'read': time.time(), 'segments': segs, 'error': None}
    with _LOCK:
        _CACHE[sid] = c
        db.set_setting(f'sheet:{sid}', json.dumps({'read': c['read'], 'segments': segs}))
    return c


def load(sid, fresh=False):
    """The sheet's segments. fresh: read it now (an unreadable sheet keeps the last good copy, and raises only if
    there is none). Otherwise the cached copy, re-read in the background once it is older than DRIVE_LIST_TTL."""
    c = _cached(sid)
    if fresh or c is None:
        try:
            return _refresh(sid)['segments']
        except SheetError as e:
            print('Sheet read failed:', e)
            c = _cached(sid)
            if c is None:
                raise
            return c['segments']
    if time.time() - c['read'] > config.DRIVE_LIST_TTL and sid not in _REFRESHING:
        _REFRESHING.add(sid)

        def run():
            try:
                _refresh(sid)
            except Exception as e:      # offline, unshared: keep the last copy
                print('Sheet read failed:', e)
            finally:
                _REFRESHING.discard(sid)
        threading.Thread(target=run, daemon=True).start()
    return c['segments']


def status(sid):
    c = _cached(sid) or {}
    return {'id': sid, 'link': link(sid), 'read': c.get('read'), 'error': c.get('error')}
