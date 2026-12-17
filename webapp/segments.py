"""Action segments of workflow videos on Google Drive (see sheet.py).

In Drive mode each segment of the sheet is one "video" of the annotator: its clip is cut from the downloaded
workflow video into <source root>/_segments/<video stem>/<UID>_<start>-<end>.mp4, and that path below the source
root is what the folder listing returns, so keys, frame extraction, SAM2, review and Finish work on it unchanged.
"""
import json
import os
import re
import subprocess
import threading
import time

import cv2

from . import config, db, sheet

_NO_WINDOW = getattr(subprocess, 'CREATE_NO_WINDOW', 0)


# ---------------------------------------------------------------- the segments of a Drive source
def _stem(rel):
    return os.path.splitext(rel.rsplit('/', 1)[-1])[0]


def seg_rel(seg, workflow_rel):
    """Path of a segment's clip below the source root: _segments/<video stem>/<UID>_<start>-<end>.mp4."""
    return f"{config.SEGMENT_DIR}/{_stem(workflow_rel)}/{seg['uid']}_{seg['start_f']}-{seg['end_f']}.mp4"


def _part(s):
    """A label as part of a file name: 'Front cover' -> 'Front-cover'."""
    s = re.sub(r'\s+', '-', (s or '').strip())
    return re.sub(r'[^\w.-]+', '', s, flags=re.UNICODE).strip('.-') or 'none'


def seg_stem(seg, workflow_rel):
    """File stem of a segment's saved clip and frames: <video stem>_<NN>_<UID>."""
    return f"{_stem(workflow_rel)}_{(seg['index'] or 0):02d}_{seg['uid']}"


def dest_rel(seg, workflow_rel):
    """The segment's folder below Workflows/Annotations: <Group>/<video stem>/<NN>_<Action>_<Component>_<UID>."""
    return (f"{_part(seg['group'])}/{_stem(workflow_rel)}/"
            f"{(seg['index'] or 0):02d}_{_part(seg['action'])}_{_part(seg['component'])}_{seg['uid']}")


def uid_of(rel):
    """The Action UID of a segment clip path (or key), or None for any other path."""
    parts = rel.replace('\\', '/').split('/')
    if len(parts) < 3 or parts[-3].lower() != config.SEGMENT_DIR or '_' not in parts[-1]:
        return None
    return parts[-1].rsplit('_', 1)[0]


def _pairs(src):
    segs = sheet.load(src['sheet']) if src.get('sheet') else []
    return sheet.match(segs, src.get('files') or [])


_SUPERSEDED = {}           # source id -> sheet read time it was last checked against
_SHORT = {}                # (source id, clip path) -> why it could not be cut (End after the end of the video)


def mark_short(src, rel, why):
    """A clip whose row's End is after the end of its video: listed as a problem, no longer offered. A new range in
    the sheet is a new clip path, so fixing the row brings it back."""
    _SHORT[(src['id'], rel)] = why


def _ok(src, s, rel):
    return not s['problem'] and (src['id'], seg_rel(s, rel)) not in _SHORT


def listing(src):
    """Clip paths of the source's segments that can be cut, in video order then action number."""
    pairs, _ = _pairs(src)
    st = sheet.status(src['sheet']) if src.get('sheet') else {}
    if st.get('read') and _SUPERSEDED.get(src['id']) != st['read']:
        _SUPERSEDED[src['id']] = st['read']
        supersede(src, pairs)
    return [seg_rel(s, rel) for s, rel in pairs if _ok(src, s, rel)]


def by_rel(src):
    """{clip path: (row, workflow video path)} of the source's segments that can be cut."""
    return {seg_rel(s, rel): (s, rel) for s, rel in _pairs(src)[0] if _ok(src, s, rel)}


def by_uid(src):
    """{UID (lower case): (row, workflow video path)} of every segment of the source in the sheet."""
    return {s['uid'].lower(): (s, rel) for s, rel in _pairs(src)[0]}


def for_rel(src, rel):
    """(the sheet's current row, workflow video path) of a clip path, by its UID; (None, None) if the row is gone.
    The row's range may differ from the clip's (edited in the sheet): callers compare seg_rel."""
    uid = uid_of(rel)
    if uid is None:
        return None, None
    return next(((s, w) for s, w in _pairs(src)[0] if s['uid'].lower() == uid.lower()), (None, None))


def unsegmented(src):
    """Workflow videos of the source that have no row in the sheet."""
    return _pairs(src)[1]


def problems(src):
    """Rows of the source's videos that can't be annotated, with why: bad or missing values, or an End after the
    end of the video (found when it was cut)."""
    out = []
    for s, rel in _pairs(src)[0]:
        why = s['problem'] or _SHORT.get((src['id'], seg_rel(s, rel)))
        if why:
            out.append({'video': rel, 'index': s['index'], 'action': s['action'], 'uid': s['uid'], 'problem': why})
    return out


# ---------------------------------------------------------------- labels edited in the sheet
_KINDS = (('TOOL', 'tool', 'Tool'), ('COMPONENT', 'component', 'Component'))


def _objects(v):
    return db.all_('SELECT o.*, (SELECT COUNT(*) FROM masks m WHERE m.video_id=o.video_id AND m.obj_id=o.id AND m.area>0)'
                   ' AS masked FROM objects o WHERE o.video_id=? AND o.deleted=0 ORDER BY o.id', v['id'])


def notes(v, seg):
    """Where the masked objects of a segment no longer match its row in the sheet ('The sheet now says Tool: ...')."""
    from . import mad
    out = []
    objs = _objects(v)
    for kind, key, label in _KINDS:
        want = mad.canonical(kind, seg.get(key))
        masked = [o for o in objs if o['cls'] == kind and o['masked']]
        if masked and not any((o['name'] or '').lower() == want.lower() for o in masked):
            out.append(f'The sheet now says {label}: {want or "none"}')
    return out


def sync_labels(v, seg):
    """Bring an open segment in line with its (edited) row: the tool and component objects made from the row and not
    masked yet take the row's new names (a tool that became 'none' is removed, a new tool is added), and the action
    follows the row. Masked objects keep their names; the returned notes say where they differ from the sheet."""
    from . import mad
    old = json.loads(v['segment'] or '{}')
    with db.tx() as c:
        objs = _objects(v)
        for kind, key, _ in _KINDS:
            want, was = mad.canonical(kind, seg.get(key)), mad.canonical(kind, old.get(key))
            if want.lower() == was.lower():
                continue
            mine = [o for o in objs if o['cls'] == kind]
            from_row = [o for o in mine if was and (o['name'] or '').lower() == was.lower()]
            for o in from_row:
                if o['masked']:
                    continue
                if want:
                    c.execute('UPDATE objects SET name=? WHERE video_id=? AND id=?', (want, v['id'], o['id']))
                else:
                    c.execute('UPDATE objects SET deleted=1 WHERE video_id=? AND id=?', (v['id'], o['id']))
            if want and not mine:
                oid = (c.execute('SELECT MAX(id) FROM objects WHERE video_id=?', (v['id'],)).fetchone()[0] or 0) + 1
                c.execute('INSERT INTO objects(video_id, id, cls, name, color, created) VALUES(?,?,?,?,?,?)',
                          (v['id'], oid, kind, want, config.PALETTE[(oid - 1) % len(config.PALETTE)], time.time()))
        stored = dict(seg, workflow_rel=old.get('workflow_rel'))
        c.execute('UPDATE videos SET action=?, segment=? WHERE id=?', (seg['action'] or None, json.dumps(stored), v['id']))
    if (seg.get('hands') or 0) != (old.get('hands') or 0):
        db.event(v['id'], 'sheet_hands_changed', was=old.get('hands'), now=seg.get('hands'))
    return notes(v, seg)


def supersede(src, pairs=None):
    """Mark the clips of the source whose row now has another range: they are hidden (their work is kept), and the
    new range is a new clip and a new video. A range set back to an earlier one makes that clip current again."""
    pairs = pairs if pairs is not None else _pairs(src)[0]
    current = {s['uid'].lower(): db.norm(os.path.join(src['root'], *seg_rel(s, rel).split('/'))) for s, rel in pairs
               if not s['problem']}
    prefix = db.norm(os.path.join(src['root'], config.SEGMENT_DIR)) + os.sep
    now = time.time()
    for v in db.all_('SELECT id, key, superseded FROM videos WHERE substr(key, 1, ?) = ?', len(prefix), prefix):
        uid = (uid_of(v['key']) or '').lower()        # keys are case-folded on Windows
        if uid not in current:
            continue                                  # row gone or a problem now: left as it is
        if v['superseded'] is None and current[uid] != v['key']:
            db.conn().execute('UPDATE videos SET superseded=? WHERE id=?', (now, v['id']))
            db.event(v['id'], 'superseded', uid=uid)
        elif v['superseded'] is not None and current[uid] == v['key']:
            db.conn().execute('UPDATE videos SET superseded=NULL WHERE id=?', (v['id'],))
            db.event(v['id'], 'current_again', uid=uid)


def ffmpeg_exe():
    import imageio_ffmpeg
    return imageio_ffmpeg.get_ffmpeg_exe()


# ---------------------------------------------------------------- cutting
def cut(job, src_path, start_f, end_f, fps, out_path):
    """Cut source frames start_f..end_f (inclusive, counted from the first decoded frame) into out_path: H.264 at
    the source size and frame rate, no audio. Written to a part file first, so a failed cut leaves nothing.
    Returns {'frames': frames cut, 'short': True if the video ended before end_f - 1 (then out_path is not written)}."""
    want = end_f - start_f + 1
    job['phase'], job['done'], job['total'] = 'Cutting the segment', 0, want
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    part = f'{out_path}.{os.getpid()}_{threading.get_ident()}.part'
    # Seek half a frame before the first wanted frame: with re-encoding, ffmpeg's input seek is exact and drops
    # the frames before that time, so the clip starts at start_f.
    args = [ffmpeg_exe(), '-hide_banner', '-nostdin', '-y', '-ss', f'{max(0.0, (start_f - 0.5) / fps):.6f}',
            '-i', src_path, '-map', '0:v:0', '-frames:v', str(want), '-c:v', 'libx264', '-crf', '18',
            '-preset', 'veryfast', '-pix_fmt', 'yuv420p', '-an', '-map_metadata', '-1',
            '-progress', 'pipe:1', '-nostats', '-f', 'mp4', part]
    err = []
    try:
        p = subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.PIPE, creationflags=_NO_WINDOW)
        t = threading.Thread(target=lambda: err.append(p.stderr.read().decode('utf-8', 'replace')), daemon=True)
        t.start()
        for line in iter(p.stdout.readline, b''):
            if line.startswith(b'frame='):
                try:
                    job['done'] = int(line[6:])
                except ValueError:
                    pass
        rc = p.wait()
        t.join(5)
        if rc:
            tail = ' '.join((''.join(err)).strip().splitlines()[-2:])[-300:]
            raise RuntimeError(f'ffmpeg could not cut the segment ({rc}): {tail}')
        cap = cv2.VideoCapture(part)
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        if n <= 0:
            raise RuntimeError('ffmpeg wrote an empty clip')
        # The video ended before end_f: no clip is kept. One frame less is the seconds' rounding at the video's
        # last frame, and the clip keeps its actual count.
        short = n < want - 1
        if not short:
            os.replace(part, out_path)
    finally:
        if os.path.exists(part):
            os.remove(part)
    job['done'] = n
    return {'frames': n, 'short': short}
