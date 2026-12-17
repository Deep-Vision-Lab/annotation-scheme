"""segments.cut: a frame-exact clip of a workflow video. Run: ..\\.venv\\Scripts\\python.exe -m tests.test_cut"""
import glob
import os
import shutil
import tempfile
import time

import cv2
import numpy as np

from webapp import segments

# a real GoPro HEVC file of 201 frames (29.97 fps); set ANNOT_TEST_VIDEO to one of yours
SRC = os.environ.get('ANNOT_TEST_VIDEO', r'D:\annot_test\fake_drive\ROOTIDB7654321\Rec_Day1\GX020001.MP4')
TMP = tempfile.mkdtemp(prefix='cut_test_')
_FRAMES = {}


def frames(path):
    """Every frame of a video, decoded in order, grey and 320 wide."""
    if path not in _FRAMES:
        cap, out = cv2.VideoCapture(path), []
        while True:
            ok, img = cap.read()
            if not ok:
                break
            g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            out.append(cv2.resize(g, (320, int(320 * g.shape[0] / g.shape[1]))).astype(np.float32))
        cap.release()
        _FRAMES[path] = out
    return _FRAMES[path]


def best_match(img, around):
    """(index in `around` whose source frame is closest to img, its mean abs difference)."""
    src = frames(SRC)
    d = {i: float(np.abs(src[i] - img).mean()) for i in around if 0 <= i < len(src)}
    i = min(d, key=d.get)
    return i, d[i]


def job():
    return {'done': 0, 'total': 0, 'phase': ''}


def test_cut_exact():
    out = os.path.join(TMP, 'a.mp4')
    t0 = time.time()
    r = segments.cut(job(), SRC, 60, 89, 29.97, out)
    print(f'  cut 30 frames of 5.3K HEVC in {time.time() - t0:.1f} s')
    assert r == {'frames': 30, 'short': False}, r
    got = frames(out)
    assert len(got) == 30, len(got)
    i, d = best_match(got[0], range(57, 64))
    assert i == 60 and d < 4, (i, d)
    i, d = best_match(got[-1], range(86, 93))
    assert i == 89 and d < 4, (i, d)


def test_cut_from_zero():
    out = os.path.join(TMP, 'b.mp4')
    r = segments.cut(job(), SRC, 0, 9, 29.97, out)
    assert r['frames'] == 10, r
    i, d = best_match(frames(out)[0], range(0, 4))
    assert i == 0 and d < 4, (i, d)


def test_cut_past_end_reports_short():
    out = os.path.join(TMP, 'c.mp4')
    n = len(frames(SRC))
    r = segments.cut(job(), SRC, n - 20, n + 50, 29.97, out)
    assert r['short'] is True and r['frames'] == 20, r
    assert not os.path.exists(out) and not glob.glob(out + '*')     # a short clip is never left under its name


def test_cut_end_one_past_is_ok():
    # the sheet's End rounds to one frame past the last one: the actual count is used (spec: off by one)
    out = os.path.join(TMP, 'e.mp4')
    n = len(frames(SRC))
    r = segments.cut(job(), SRC, n - 20, n, 29.97, out)
    assert r == {'frames': 20, 'short': False}, r
    assert len(frames(out)) == 20


def test_cut_failure_leaves_no_file():
    out = os.path.join(TMP, 'd.mp4')
    try:
        segments.cut(job(), os.path.join(TMP, 'missing.MP4'), 0, 9, 29.97, out)
    except RuntimeError:
        pass
    else:
        raise AssertionError('no RuntimeError')
    assert not os.path.exists(out) and not glob.glob(out + '*'), os.listdir(TMP)


if __name__ == '__main__':
    if not os.path.isfile(SRC):
        print('skipped: set ANNOT_TEST_VIDEO to a 201-frame GoPro video'); raise SystemExit(0)
    for name, fn in list(globals().items()):
        if name.startswith('test_'):
            fn()
            print('pass', name)
    shutil.rmtree(TMP, ignore_errors=True)
    print('OK')
