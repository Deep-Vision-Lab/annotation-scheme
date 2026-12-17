"""Annotations already in the metadata DB (rows with an annotation_path): the old scheme's videos, and videos
published from another annotator folder. They are only viewed here, not edited.

Their annotations.json (5-13 MB) and images/ (the annotated frames, 640 px wide) are on the cluster under the
row's annotation_path. They are read with rclone directly, not through the rclone mount, whose cache is on C:.
Per video, <DATA_DIR>/old_ann/<db id>/ keeps
  ann.json    the polygons, simplified to 0.5 px (a few hundred KB instead of MBs), and the category names
  thumbs/     the three list pictures, drawn once (only their three frames are downloaded for them)
  images/     the frames, only while needed: the least recently viewed are dropped beyond config.OLD_CACHE_MB.
First look at a video: about 9 s for its list pictures, 10-25 s for the viewer (all frames). Then instant.
"""
import contextlib
import json
import os
import re
import shutil
import threading
import time

import cv2
import numpy as np

from . import config, db, engine, mad, publish
from .masks import describe

CACHE_VERSION = 2                               # ann.json layout; an older one is downloaded again
_locks, _locks_guard = {}, threading.Lock()
_rclone_slots = threading.Semaphore(4)          # at most 4 downloads at once (a page of the list asks for 40 videos)


class OldAnnError(RuntimeError):
    pass


def _lock(db_id):
    with _locks_guard:
        return _locks.setdefault(db_id, threading.Lock())


def cache_root():
    return os.path.join(config.DATA_DIR, 'old_ann')


def _dir(db_id):
    return os.path.join(cache_root(), str(int(db_id)))


def _row(db_id):
    r = mad.row_by_id(db_id)
    path = mad._clean(r.get('annotation_path')) if r else ''
    if not path:
        raise OldAnnError(f'DB id {db_id} has no annotation_path')
    return r, path


def _remote_dir(ann_path):
    if not config.CLUSTER_REMOTE:
        raise OldAnnError('No cluster folder to read annotations from: set ANNOT_CLUSTER_REMOTE (in annot.env)')
    d = ann_path.replace('\\', '/').rsplit('/', 1)[0] if ann_path.lower().endswith('.json') else ann_path
    return '/'.join([config.CLUSTER_REMOTE.rstrip('/\\'), d.strip('/')])


def _polys(seg):
    """Polygons of a COCO segmentation as float arrays of points ([[x, y], ...] or flat [x, y, x, y, ...])."""
    if not isinstance(seg, list):
        return []                                   # RLE: not used by the MAD annotations
    out = []
    for p in seg:
        a = np.asarray(p, dtype=np.float32).reshape(-1, 2) if p else None
        if a is not None and len(a) >= 3:
            out.append(a)
    return out


def _compact(src, ann_path):
    with open(src, encoding='utf-8') as fh:
        d = json.load(fh)
    imgs = sorted(d.get('images') or [], key=lambda i: i['id'])
    pos = {im['id']: k for k, im in enumerate(imgs)}
    per = [[] for _ in imgs]
    for a in d.get('annotations') or []:
        k = pos.get(a.get('image_id'))
        if k is None:
            continue
        ps = []
        for p in _polys(a.get('segmentation')):
            p = cv2.approxPolyDP(p.reshape(-1, 1, 2), 0.5, True).reshape(-1)
            ps.append([round(float(x), 1) for x in p])
        if ps:
            # [category, polygons, instance id, hand side]: the last two only in exports made by this annotator
            per[k].append([a.get('category_id'), ps, a.get('instance_id'), a.get('hand_side')])
    used = {x[0] for y in per for x in y}
    cats = {str(c['id']): [c['name'], (c.get('supercategory') or '').upper()] for c in d.get('categories') or [] if c['id'] in used}
    return {'v': CACHE_VERSION, 'annotation_path': ann_path,
            'images': [[im['file_name'], im.get('width') or 0, im.get('height') or 0] for im in imgs],
            'cats': cats, 'anns': per, 'info': d.get('info') or None}


def _copy(ann_path, src_sub, dst, files=None, *extra):
    """rclone copy of <video folder>/<src_sub> on the cluster into dst. With files (paths relative to it), only
    those, without listing the folder (listing an images/ folder over sftp takes seconds)."""
    src = _remote_dir(ann_path) + (f'/{src_sub}' if src_sub else '')
    args = ['copy', src, dst, *extra]
    if files is not None:
        os.makedirs(dst, exist_ok=True)
        lst = dst.rstrip('\\/') + '.files.txt'
        with open(lst, 'w', encoding='utf-8') as fh:
            fh.write('\n'.join(files) + '\n')
        args += ['--files-from-raw', lst, '--no-traverse']
    try:
        with _rclone_slots:
            publish._rc(*args, timeout=900)
    except publish.PublishError as e:
        raise OldAnnError(f'Could not read {ann_path} from the cluster: {e}')
    finally:
        if files is not None:
            with contextlib.suppress(OSError):
                os.remove(lst)


def _get_json(db_id):
    _, ann_path = _row(db_id)
    d = _dir(db_id)
    tmp = d + '.json.part'
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(d, exist_ok=True)
    name = os.path.basename(ann_path)
    try:
        _copy(ann_path, '', tmp, [name])
        if not os.path.isfile(os.path.join(tmp, name)):
            raise OldAnnError(f'{ann_path} is not on the cluster')
        c = _compact(os.path.join(tmp, name), ann_path)
        with open(os.path.join(d, 'ann.json.tmp'), 'w', encoding='utf-8') as fh:
            json.dump(c, fh, separators=(',', ':'))
        os.replace(os.path.join(d, 'ann.json.tmp'), os.path.join(d, 'ann.json'))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def _get_images(db_id, ann_path, names=None):
    """All frames of a video (the viewer), or only `names` (the list pictures) into images/."""
    d = _dir(db_id)
    if names is not None:
        _copy(ann_path, 'images', os.path.join(d, 'images'), names)
        return
    tmp = d + '.img.part'
    shutil.rmtree(tmp, ignore_errors=True)
    try:
        _copy(ann_path, 'images', tmp, None, '--transfers', '32', '--checkers', '32')
        shutil.rmtree(os.path.join(d, 'images'), ignore_errors=True)
        os.replace(tmp, os.path.join(d, 'images'))
        open(os.path.join(d, 'images', '.complete'), 'w').close()
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def _touch(db_id):
    p = os.path.join(_dir(db_id), 'used')
    with open(p, 'w') as fh:
        fh.write(str(time.time()))


def _trim(keep):
    """Drop the images of the least recently viewed videos while the cache is over config.OLD_CACHE_MB
    (ann.json and the thumbnails stay: they are small)."""
    root = cache_root()
    if not os.path.isdir(root):
        return
    dirs = []
    for name in os.listdir(root):
        im = os.path.join(root, name, 'images')
        if name != str(keep) and os.path.isdir(im):
            size = sum(e.stat().st_size for e in os.scandir(im) if e.is_file())
            used = os.path.join(root, name, 'used')
            dirs.append((os.path.getmtime(used) if os.path.isfile(used) else 0, size, im))
    total, cap = sum(s for _, s, _ in dirs), config.OLD_CACHE_MB << 20
    for used, size, im in sorted(dirs):
        if total <= cap or used > time.time() - 120:     # never pull frames from under a page being drawn
            break
        shutil.rmtree(im, ignore_errors=True)
        total -= size


def load(db_id, images=False, only=None):
    """The compact annotations of a DB video (downloaded the first time). With images, also all its frames;
    with only (image indexes), just those frames."""
    with _lock(db_id):
        d = _dir(db_id)
        c = None
        if os.path.isfile(os.path.join(d, 'ann.json')):
            with open(os.path.join(d, 'ann.json'), encoding='utf-8') as fh:
                c = json.load(fh)
        if c is None or c.get('v') != CACHE_VERSION:
            _get_json(db_id)
            with open(os.path.join(d, 'ann.json'), encoding='utf-8') as fh:
                c = json.load(fh)
        complete = os.path.isfile(os.path.join(d, 'images', '.complete'))
        if images and not complete:
            _get_images(db_id, c['annotation_path'])
            _trim(keep=db_id)
        elif only and not complete:
            names = [c['images'][k][0] for k in only if 0 <= k < len(c['images'])]
            missing = [n for n in names if not os.path.isfile(os.path.join(d, 'images', n))]
            if missing:
                _get_images(db_id, c['annotation_path'], missing)
                _trim(keep=db_id)
        _touch(db_id)
        return c


def _frame_no(name):
    m = re.search(r'_(\d+)\.\w+$', name)
    return int(m.group(1)) if m else None


def info(db_id):
    """What the viewer needs: frames (annotated images, in order), categories and counts."""
    r, ann_path = _row(db_id)
    c = load(db_id, images=True)
    counts = {}
    for y in c['anns']:
        for x in y:
            counts[str(x[0])] = counts.get(str(x[0]), 0) + 1
    return {'db_id': db_id, 'video_path': r.get('video_path'), 'annotation_path': ann_path,
            'action': mad._clean(r.get('category')), 'tool': mad._clean(r.get('tool')),
            'device': mad._clean(r.get('device')), 'component': mad._clean(r.get('component')),
            'hands': r.get('hands'), 'video_frames': r.get('length_'),
            'images': [{'file': f, 'frame': _frame_no(f), 'objects': len(c['anns'][k])} for k, (f, _, _) in enumerate(c['images'])],
            'categories': [{'id': int(k), 'name': n[0], 'color': _color(int(k)), 'annotations': counts.get(k, 0)}
                           for k, n in sorted(c['cats'].items(), key=lambda kv: int(kv[0]))]}


def _color(cat):
    return config.PALETTE[int(cat) % len(config.PALETTE)] if cat is not None else '#ffffff'


def _bgr(hexcol):
    h = hexcol.lstrip('#')
    return int(h[4:6], 16), int(h[2:4], 16), int(h[0:2], 16)


def _render(c, d, k, width):
    f, iw, ih = c['images'][k]
    img = cv2.imread(os.path.join(d, 'images', f))
    if img is None:
        return None
    iw, ih = iw or img.shape[1], ih or img.shape[0]
    h = int(round(img.shape[0] * width / img.shape[1] / 2) * 2)
    img = cv2.resize(img, (width, h), interpolation=cv2.INTER_AREA if width < img.shape[1] else cv2.INTER_LINEAR)
    sx, sy = width / iw, h / ih
    drawn = img.copy()
    for x in c['anns'][k]:
        cat, ps = x[0], x[1]
        col = _bgr(_color(cat))
        pts = [np.round(np.asarray(p, np.float32).reshape(-1, 2) * (sx, sy)).astype(np.int32) for p in ps]
        over = drawn.copy()
        cv2.fillPoly(over, pts, col)
        drawn = cv2.addWeighted(over, 0.45, drawn, 0.55, 0)
        cv2.polylines(drawn, pts, True, col, 1, cv2.LINE_AA)
        x, y = int(min(p[:, 0].min() for p in pts)), int(min(p[:, 1].min() for p in pts))
        label = c['cats'].get(str(cat), [str(cat)])[0]
        fs = 0.4 if width <= 400 else 0.55
        cv2.putText(drawn, label, (x, max(12, y - 4)), cv2.FONT_HERSHEY_SIMPLEX, fs, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(drawn, label, (x, max(12, y - 4)), cv2.FONT_HERSHEY_SIMPLEX, fs, col, 1, cv2.LINE_AA)
    ok, buf = cv2.imencode('.jpg', drawn, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return buf.tobytes() if ok else None


def frame(db_id, k, width=960):
    """JPEG of the k-th annotated image of a DB video with its polygons drawn."""
    c = load(db_id, images=True)
    if not 0 <= k < len(c['images']):
        return None
    return _render(c, _dir(db_id), k, width)


def strip(db_id, width=320):
    """The list picture: frames a quarter, half and three quarters into the video, each `width` px wide, side by
    side (one request per video: a browser asks a server at most 6 things at once)."""
    d = _dir(db_id)
    p = os.path.join(d, 'thumbs', f'strip_{width}.jpg')
    if os.path.isfile(p):
        with open(p, 'rb') as fh:
            return fh.read()
    c = load(db_id)
    n = len(c['images'])
    if not n:
        return None
    ks = [round((n - 1) * q / 4) for q in (1, 2, 3)] if n > 2 else [0]
    c = load(db_id, only=sorted(set(ks)))                           # only these frames are downloaded
    parts = []
    for k in ks:
        b = _render(c, d, k, width)
        if b is None:
            return None
        parts.append(cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_COLOR))
    h = max(x.shape[0] for x in parts)
    gap = np.full((h, 3, 3), (15, 13, 11), np.uint8)
    row = []
    for x in parts:
        if x.shape[0] < h:
            x = cv2.copyMakeBorder(x, 0, h - x.shape[0], 0, 0, cv2.BORDER_CONSTANT, value=(15, 13, 11))
        row += [x, gap]
    ok, buf = cv2.imencode('.jpg', np.hstack(row[:-1]), [cv2.IMWRITE_JPEG_QUALITY, 82])
    b = buf.tobytes() if ok else None
    if b:
        os.makedirs(os.path.join(d, 'thumbs'), exist_ok=True)
        with open(p + '.tmp', 'wb') as fh:
            fh.write(b)
        os.replace(p + '.tmp', p)
    return b


# ================================================================ load an annotation in, to check and correct it
KIND_ORDER = {'TOOL': 0, 'DEVICE': 1, 'COMPONENT': 2, 'HAND': 3}


def _center(ps):
    a = np.concatenate([np.asarray(p, np.float32).reshape(-1, 2) for p in ps])
    return a.mean(axis=0)


def _instances(c):
    """The annotations grouped into objects: [{'cat', 'frames': {image index: polygons}, 'side'}].
    Exports of this annotator carry instance ids. The old scheme has none: per category, the annotations of
    each frame are matched to the objects of the previous frames by nearest centre (two hands, two
    connectors...); an annotation left over starts a new object."""
    by_cat = {}
    for k, anns in enumerate(c['anns']):
        for x in anns:
            by_cat.setdefault(x[0], []).append((k, x[1], x[2] if len(x) > 2 else None, x[3] if len(x) > 3 else None))
    out = []
    for cat, items in by_cat.items():
        if all(i[2] is not None for i in items):
            objs = {}
            for k, ps, inst, side in items:
                o = objs.setdefault(inst, {'cat': cat, 'frames': {}, 'side': side})
                o['frames'].setdefault(k, []).extend(ps)
            out += objs.values()
            continue
        tracks = []                                     # {'cat', 'frames', 'last': centre}
        per = {}
        for k, ps, _, _ in items:
            per.setdefault(k, []).append(ps)
        for k in sorted(per):
            dets = [(_center(ps), ps) for ps in per[k]]
            pairs = sorted((float(np.linalg.norm(t['last'] - d[0])), ti, di)
                           for ti, t in enumerate(tracks) for di, d in enumerate(dets))
            used_t, used_d = set(), set()
            for _, ti, di in pairs:
                if ti in used_t or di in used_d:
                    continue
                used_t.add(ti); used_d.add(di)
                tracks[ti]['frames'][k] = dets[di][1]
                tracks[ti]['last'] = dets[di][0]
            for di, d in enumerate(dets):
                if di not in used_d:
                    tracks.append({'cat': cat, 'frames': {k: d[1]}, 'last': d[0], 'side': None})
        out += tracks
    return out


def _names(insts, c, row):
    """Kind and name of each object. The DB names win (they are the source of truth for categories): an old
    name equal to a DB value takes the DB spelling and column; a kind with one object and a DB value gets that
    value. Otherwise the old name stays. Returns the renames done."""
    dbv = {'TOOL': mad._clean(row.get('tool')), 'DEVICE': mad._clean(row.get('device')),
           'COMPONENT': mad._clean(row.get('component'))}
    taken, renamed = set(), []
    for o in insts:
        name, sup = c['cats'].get(str(o['cat']), [str(o['cat']), ''])
        o['old'] = name
        if name.lower() == 'hands':
            o['kind'], o['name'] = 'HAND', 'hands'
            continue
        o['kind'], o['name'] = (sup if sup in ('TOOL', 'DEVICE', 'COMPONENT') else 'TOOL'), name
        for k, v in dbv.items():
            if v and v.lower() == name.lower():
                o['kind'], o['name'] = k, mad.canonical(k, v)
                taken.add(k)
    for k, v in dbv.items():
        cand = [o for o in insts if o['kind'] == k and o['name'] == o['old'] and k not in taken]
        if v and len(cand) == 1 and len([o for o in insts if o['kind'] == k]) == 1:
            cand[0]['name'] = mad.canonical(k, v)
            renamed.append((cand[0]['old'], cand[0]['name']))
    for o in insts:
        if o['kind'] not in ('HAND',) and o['name'] == o['old']:
            o['name'] = mad.canonical(o['kind'], o['name'])
    hands = [o for o in insts if o['kind'] == 'HAND']
    if all(o.get('side') in ('left', 'right') for o in hands) and hands:
        for o in hands:
            o['name'] = f"{o['side']} hand"
    elif len(hands) == 2:
        # two hands: the one more to the left of the picture is the left hand (egocentric videos)
        xs = [np.mean([_center(ps)[0] for ps in o['frames'].values()]) for o in hands]
        left = int(np.argmin(xs))
        hands[left]['name'], hands[1 - left]['name'] = 'left hand', 'right hand'
    return renamed


def import_video(db_id):
    """Load an annotation already in the DB in as masks, so it is checked and corrected like a video finished
    here: the video becomes a finished video of the MAD dataset folder (published, on the cluster), its
    annotations.json becomes objects and masks at the working size, every frame counts as reviewed, and
    Finish video later writes the corrections to the same folder (export_names). Returns where to open it."""
    r, ann_path = _row(db_id)
    vp = (r.get('video_path') or '').replace('\\', '/').strip('/')
    head = os.path.basename(config.MAD_DATASET).lower() + '/'
    rel = vp[len(head):] if vp.lower().startswith(head) else vp
    switched = False
    if db.norm(engine.video_root()) != db.norm(config.MAD_DATASET):
        if not os.path.isdir(config.MAD_DATASET):
            raise OldAnnError(f'The MAD dataset folder is not available ({config.MAD_DATASET}): is the cluster mounted?')
        db.set_setting('video_root', os.path.realpath(config.MAD_DATASET))
        switched = True
    with _lock(('import', db_id)):
        try:
            v = engine.get_or_create_video(rel)
        except FileNotFoundError:
            raise OldAnnError(f'{vp} is not in the MAD dataset folder')
        except RuntimeError as e:
            raise OldAnnError(str(e))
        v = engine.link_metadata(v)
        res = {'key': rel, 'switched': switched, 'id': v['id']}
        if v['status'] in ('done', 'saving'):
            return {**res, 'already': True}
        if db.one('SELECT 1 AS x FROM masks WHERE video_id=? AND area>0 LIMIT 1', v['id']):
            raise OldAnnError(f'{rel} already has masks made in this annotator: open it from the video list')
        c = load(db_id)
        insts = [o for o in _instances(c) if o['frames']]
        renamed = _names(insts, c, r)
        insts.sort(key=lambda o: (KIND_ORDER.get(o['kind'], 9), -len(o['frames'])))
        W, H, n = v['work_w'], v['work_h'], v['frames']
        now = time.time()
        skipped = set()
        with db.tx() as cx:
            cx.execute('UPDATE objects SET deleted=1 WHERE video_id=?', (v['id'],))     # objects pre-filled by an open
            base = cx.execute('SELECT COALESCE(MAX(id), 0) FROM objects WHERE video_id=?', (v['id'],)).fetchone()[0]
            for i, o in enumerate(insts):
                oid = base + i + 1
                cx.execute('INSERT INTO objects(video_id, id, cls, name, color, created) VALUES(?,?,?,?,?,?)',
                           (v['id'], oid, o['kind'], o['name'], config.PALETTE[i % len(config.PALETTE)], now))
                for k, ps in o['frames'].items():
                    f_name, iw, ih = c['images'][k]
                    f = _frame_no(f_name)
                    f = k if f is None else f
                    if not 0 <= f < n:
                        skipped.add(f)
                        continue
                    sx, sy = W / (iw or 640), H / (ih or 360)
                    m = np.zeros((H, W), np.uint8)
                    cv2.fillPoly(m, [np.round(np.asarray(p, np.float32).reshape(-1, 2) * (sx, sy)).astype(np.int32) for p in ps], 1)
                    db.put_mask(cx, v['id'], oid, f, describe(m > 0, 10.0), 'import')
                o['id'] = oid
            cx.executemany('INSERT OR IGNORE INTO reviews VALUES(?,?,?)', [(v['id'], f, now) for f in range(n)])
            cx.execute("UPDATE videos SET status='done', prefilled=1, updated=?, published=?, published_path=?, "
                       'imported=?, edited=NULL WHERE id=?', (now, now, ann_path, now, v['id']))
            for o in insts:
                engine.recompute_flags(cx, v['id'], o['id'], None, W, H)
        db.event(v['id'], 'import', db_id=db_id, annotation_path=ann_path, objects=len(insts),
                 renamed=renamed, skipped_frames=sorted(skipped))
        return {**res, 'objects': [{'kind': o['kind'], 'name': o['name'], 'old': o['old'], 'frames': len(o['frames'])}
                                   for o in insts],
                'renamed': renamed, 'skipped_frames': sorted(skipped), 'images': len(c['images'])}
