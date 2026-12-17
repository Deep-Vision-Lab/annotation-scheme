"""Segments of a Drive workflow video: listing, prepare (download + cut), open, labels, export and upload.
Uses a fake Drive (local folders) and a fake sheet. Run: ..\\.venv\\Scripts\\python.exe -m tests.test_segments"""
import json
import os
import shutil
import sys
import tempfile
import time

TMP = tempfile.mkdtemp(prefix='seg_test_')
FAKE = os.path.join(TMP, 'fake')
os.environ['ANNOT_DATA_DIR'] = os.path.join(TMP, 'data')
os.environ['ANNOT_DRIVE_DIR'] = os.path.join(TMP, 'drive')
os.environ['ANNOT_DRIVE_FAKE_ROOT'] = FAKE
os.environ['ANNOT_DRIVE_CONF'] = os.path.join(TMP, 'rclone.conf')      # a config with a (dummy) token
os.makedirs(TMP, exist_ok=True)
with open(os.environ['ANNOT_DRIVE_CONF'], 'w') as _f:
    _f.write('[gdrive]\ntype = local\ntoken = {}\n')

import cv2  # noqa: E402

from webapp import config, db, drive, engine, segments, sheet  # noqa: E402
from tests.xlsx_fixture import write_xlsx  # noqa: E402

SRC_VIDEO = os.environ.get('ANNOT_TEST_VIDEO', r'D:\annot_test\fake_drive\ROOTIDB7654321\Rec_Day1\GX020001.MP4')  # 201 f, 29.97 fps
HEAD = ['Group', 'Video Name', 'Video ID', 'Action #', 'Action', 'Hands', 'Tool', 'Component', 'Start (s)', 'End (s)',
        'Start Frame', 'End Frame', 'FPS', 'Notes', 'Action UID']
LINK = 'https://drive.google.com/drive/folders/SRCFOLDER01'
SID = 'FAKESHEET0000000000001'


def row(uid, idx, start, end, tool='None (hands only)', comp='Fan', hands='2.0', action='Remove'):
    return ['G1', 'GX020001.MP4', '', f'{idx}.0', action, hands, tool, comp, start, end, None, None, '29.97', None, uid]


def write_sheet(rows):
    write_xlsx(os.path.join(FAKE, SID + '.xlsx'), {'Annotations': [HEAD] + rows, 'Vocabulary': [['Actions'], ['Remove']]})


ROWS = [row('u1', 1, '0.5', '1.5', tool='Phillips screwdriver'), row('u2', 2, '2.0', '3.0', comp='Cable', hands='1.0')]
R1, R2 = '_segments/GX020001/u1_14-44.mp4', '_segments/GX020001/u2_59-89.mp4'
SRC = None


def wait(j):
    while j['state'] in ('queued', 'running'):
        time.sleep(0.2)
    assert j['state'] == 'done', j
    return j


def nframes(p):
    c = cv2.VideoCapture(p)
    n = int(c.get(cv2.CAP_PROP_FRAME_COUNT))
    c.release()
    return n


def objs(v):
    return [(o['cls'], o['name'].lower()) for o in db.all_('SELECT * FROM objects WHERE video_id=? AND deleted=0 ORDER BY id', v['id'])]


def test_listing():
    global SRC
    os.makedirs(os.path.join(FAKE, 'SRCFOLDER01'))
    shutil.copy(SRC_VIDEO, os.path.join(FAKE, 'SRCFOLDER01', 'GX020001.MP4'))
    write_sheet(ROWS)
    db.init()
    SRC = drive.add(LINK, SID)
    engine.ROOT.set(SRC['root'])
    assert SRC['sheet'] == SID and db.setting('last_sheet') == SID
    assert engine.list_video_files() == [R1, R2], engine.list_video_files()
    assert segments.unsegmented(SRC) == []
    shutil.copy(SRC_VIDEO, os.path.join(FAKE, 'SRCFOLDER01', 'GX020002.MP4'))
    SRC = drive.add(LINK, '')                       # empty sheet field: the last sheet used
    assert SRC['sheet'] == SID
    assert segments.unsegmented(SRC) == ['GX020002.MP4'], segments.unsegmented(SRC)
    assert engine.list_video_files() == [R1, R2]


def test_bad_sheet_on_add():
    try:
        drive.add(LINK, 'NOSUCHSHEET00000000000')
    except drive.DriveError as e:
        assert 'NOSUCHSHEET00000000000' in str(e) or 'sheet' in str(e).lower(), e
    else:
        raise AssertionError('a missing sheet must fail the folder change')


def test_two_segments_one_download():
    assert engine.needs_prepare(R1) and engine.needs_prepare(R2)
    j1, j2 = engine.prepare_job(R1), engine.prepare_job(R2)
    assert engine.prepare_job(R1) is j1                         # one job per segment
    wait(j1), wait(j2)
    downloads = [j for j in engine.JOBS.values() if j['kind'] == 'download']
    assert len(downloads) == 1, downloads
    for r in (R1, R2):
        p = os.path.join(SRC['root'], *r.split('/'))
        assert nframes(p) == 31, (r, nframes(p))
    assert not engine.needs_prepare(R1) and engine.prepare_job(R1) is None


def test_prefill_from_row():
    v1 = engine.get_or_create_video(R1)
    engine.prefill_objects(v1)
    v1 = db.one('SELECT * FROM videos WHERE id=?', v1['id'])
    assert v1['frames'] == 31 and v1['action'] == 'Remove', dict(v1)
    assert json.loads(v1['segment'])['uid'] == 'u1'
    assert objs(v1) == [('TOOL', 'phillips screwdriver'), ('COMPONENT', 'fan'), ('HAND', 'left hand'),
                        ('HAND', 'right hand')], objs(v1)
    v2 = engine.get_or_create_video(R2)
    engine.prefill_objects(v2)
    assert objs(v2) == [('COMPONENT', 'cable'), ('HAND', 'hands')], objs(v2)


def test_range_edit_supersedes():
    old = engine.find_video(R1)
    write_sheet([row('u1', 1, '1.0', '2.0', tool='Phillips screwdriver'), ROWS[1], row('u3', 3, '5.0', '4.0')])
    sheet.load(SID, fresh=True)
    files = engine.list_video_files()
    assert files == ['_segments/GX020001/u1_29-59.mp4', R2], files
    assert db.one('SELECT superseded FROM videos WHERE id=?', old['id'])['superseded'] is not None
    assert engine.find_video(R2)['superseded'] is None
    assert engine.find_video(files[0]) is None                     # the new range is a new video when opened
    probs = segments.problems(SRC)
    assert [(p['index'], p['problem']) for p in probs] == [(3, 'End is not after Start')], probs


def test_range_revert_unsupersedes():
    # the student puts u1 back to its first range: the first clip (and its work) is the current one again
    old = engine.find_video(R1)
    write_sheet(ROWS)
    sheet.load(SID, fresh=True)
    assert engine.list_video_files() == [R1, R2]
    assert engine.find_video(R1)['superseded'] is None, dict(engine.find_video(R1))
    assert engine.find_video(R1)['id'] == old['id']
    write_sheet([row('u1', 1, '1.0', '2.0', tool='Phillips screwdriver'), ROWS[1]])     # and the edit again
    sheet.load(SID, fresh=True)
    assert engine.list_video_files()[0] == '_segments/GX020001/u1_29-59.mp4'
    assert engine.find_video(R1)['superseded'] is not None


def mask(v, cls, frame=0):
    o = db.one('SELECT * FROM objects WHERE video_id=? AND cls=? AND deleted=0', v['id'], cls)
    db.conn().execute('INSERT OR REPLACE INTO masks(video_id, obj_id, frame, score, area, bbox, polys, rle, flags, src) '
                      'VALUES(?,?,?,?,?,?,?,?,?,?)', (v['id'], o['id'], frame, 1.0, 100, '[0,0,10,10]',
                                                     '[[0,0,10,0,10,10]]', '{"size":[1,1],"counts":[0,1]}', '[]', 'test'))


def current(rel):
    return engine.segment_of(rel)[0]


def test_labels_follow_sheet():
    # u2 (no tool, Cable) is open with its component masked; the sheet then says Insert, Wrench, Fan
    v2 = engine.find_video(R2)
    mask(v2, 'COMPONENT')
    write_sheet([row('u1', 1, '1.0', '2.0', tool='Phillips screwdriver'),
                 row('u2', 2, '2.0', '3.0', tool='Wrench', comp='Fan', hands='1.0', action='Insert')])
    sheet.load(SID, fresh=True)
    notes = segments.sync_labels(v2, current(R2))
    v2 = engine.find_video(R2)
    assert objs(v2) == [('COMPONENT', 'cable'), ('HAND', 'hands'), ('TOOL', 'wrench')], objs(v2)
    assert any('Component: Fan' in n for n in notes) and not any('Tool' in n for n in notes), notes
    assert v2['action'] == 'Insert' and json.loads(v2['segment'])['component'] == 'Fan'
    # the new u1 cut: nothing masked, so its tool follows the sheet (renamed, then removed)
    r1 = engine.list_video_files()[0]
    wait(engine.prepare_job(r1))
    v1 = engine.get_or_create_video(r1)
    engine.prefill_objects(v1)
    v1 = engine.find_video(r1)
    write_sheet([row('u1', 1, '1.0', '2.0', tool='Torx screwdriver'), row('u2', 2, '2.0', '3.0', tool='Wrench', comp='Fan',
                                                                              hands='1.0', action='Insert')])
    sheet.load(SID, fresh=True)
    assert segments.sync_labels(v1, current(r1)) == []
    assert ('TOOL', 'torx screwdriver') in objs(engine.find_video(r1)), objs(engine.find_video(r1))
    write_sheet([row('u1', 1, '1.0', '2.0'), row('u2', 2, '2.0', '3.0', tool='Wrench', comp='Fan', hands='1.0',
                                                  action='Insert')])
    sheet.load(SID, fresh=True)
    segments.sync_labels(engine.find_video(r1), current(r1))
    assert [c for c, _ in objs(engine.find_video(r1))] == ['COMPONENT', 'HAND', 'HAND'], objs(engine.find_video(r1))
    info = engine.segment_info(engine.find_video(R2))
    assert info['in_sheet'] and info['row']['tool'] == 'Wrench' and info['notes'] == ['The sheet now says Component: Fan'], info


def finish(v):
    db.conn().execute("UPDATE videos SET status='saving', updated=? WHERE id=?", (time.time(), v['id']))
    j = {'done': 0, 'total': 0, 'phase': '', 'background': False, 't0': time.time()}
    res = engine.finish(j, v['id'], 'polygon')
    up = wait(engine.JOBS[res['upload']['id']])
    return res, up['result']


def test_finish_uploads_segment():
    v = engine.find_video(R2)                        # u2: Insert, Wrench, Fan (component object still 'cable')
    wait(engine.start_job('extract', v['id'], engine.extract_frames, v['id'], False))
    for f in (1, 2):
        mask(v, 'COMPONENT', f)
    res, up = finish(engine.find_video(R2))
    dest = os.path.join(FAKE, config.SEGMENT_DEST_ID, 'G1', 'GX020001', '02_Insert_Fan_u2')
    assert up['dest'] == 'Workflows/Annotations/G1/GX020001/02_Insert_Fan_u2', up
    files = sorted(os.listdir(dest))
    assert files == ['GX020001_02_u2.mp4', 'annotations.json', 'images'], files
    assert nframes(os.path.join(dest, 'GX020001_02_u2.mp4')) == 31
    assert sorted(os.listdir(os.path.join(dest, 'images'))) == [f'GX020001_02_u2_0000{i}.jpg' for i in range(3)]
    info = json.load(open(os.path.join(dest, 'annotations.json')))['info']
    assert (info['source'], info['action_uid'], info['action_index'], info['start_frame'], info['end_frame']) == \
        ('google_drive_segment', 'u2', 2, 59, 89), info
    assert (info['workflow_video'], info['sheet_tool'], info['sheet_component'], info['sheet_hands']) == \
        ('G1/GX020001.MP4', 'Wrench', 'Fan', 1), info
    assert info['segment_video'] == 'GX020001_02_u2.mp4' and info['frames'] == 31 and info['action'] == 'Insert'
    assert engine.find_video(R2)['drive_dest'] == 'G1/GX020001/02_Insert_Fan_u2'
    # the component is renamed in the sheet: Finish again moves the folder on Drive
    write_sheet([row('u1', 1, '1.0', '2.0'), row('u2', 2, '2.0', '3.0', tool='Wrench', comp='Fan cover', hands='1.0',
                                                  action='Insert')])
    sheet.load(SID, fresh=True)
    res, up = finish(engine.find_video(R2))
    new = os.path.join(FAKE, config.SEGMENT_DEST_ID, 'G1', 'GX020001', '02_Insert_Fan-cover_u2')
    assert os.path.isfile(os.path.join(new, 'annotations.json')) and not os.path.exists(dest), os.listdir(os.path.dirname(new))
    assert not os.path.exists(os.path.join(config.EXPORT_DIR, 'Drive', 'Annotations', 'G1', 'GX020001', '02_Insert_Fan_u2'))


def test_missing_clip_is_cut_again():
    # frames extracted, then the clip file is lost: opening it must cut it again (Finish saves the clip)
    p = os.path.join(SRC['root'], *R2.split('/'))
    os.remove(p)
    assert engine.needs_prepare(R2)
    wait(engine.prepare_job(R2))
    assert nframes(p) == 31


U2 = dict(tool='Wrench', comp='Fan cover', hands='1.0', action='Insert')


def test_finish_after_range_change():
    # u2 is open when its End is edited: its clip keeps its own range, it can't be finished or uploaded any more
    from fastapi import HTTPException
    from webapp import server
    v = engine.find_video(R2)
    write_sheet([row('u1', 1, '1.0', '2.0'), row('u2', 2, '2.0', '3.5', **U2)])
    sheet.load(SID, fresh=True)
    assert R2 not in engine.list_video_files()
    v = engine.find_video(R2)
    assert v['superseded'] is not None
    seg, _ = engine.segment_now(v)
    assert (seg['start_f'], seg['end_f']) == (59, 89), seg
    info = engine.segment_info(v)
    assert not info['in_sheet'] and 'range' in info['notes'][0], info
    try:
        server.finish(v['id'], server.FinishBody(accept_rest=True))
    except HTTPException as e:
        assert e.status_code == 409 and 'range' in e.detail, e.detail
    else:
        raise AssertionError('a superseded segment must not be finished')
    db.conn().execute('UPDATE videos SET updated=? WHERE id=?', (time.time(), v['id']))
    assert v['id'] not in [p['id'] for p in engine.pending_uploads()]


def test_end_past_video():
    # u9's End is after the end of the video: the cut fails once, then the row is listed as a problem, not offered
    write_sheet([row('u1', 1, '1.0', '2.0'), row('u2', 2, '2.0', '3.0', **U2), row('u9', 9, '6.0', '9.0')])
    sheet.load(SID, fresh=True)
    r9 = '_segments/GX020001/u9_179-269.mp4'
    assert engine.list_video_files()[-1] == r9, engine.list_video_files()
    j = engine.prepare_job(r9)
    while j['state'] in ('queued', 'running'):
        time.sleep(0.2)
    assert j['state'] == 'error' and 'after the end' in j['error'], j
    assert r9 not in engine.list_video_files()
    assert engine.upcoming() and r9 not in engine.upcoming()
    probs = segments.problems(SRC)
    assert [(p['uid'], 'after the end' in p['problem']) for p in probs] == [('u9', True)], probs
    assert not os.path.exists(os.path.join(SRC['root'], *r9.split('/')))


if __name__ == '__main__':
    if not os.path.isfile(SRC_VIDEO):
        print('skipped: set ANNOT_TEST_VIDEO to a 201-frame GoPro video'); raise SystemExit(0)
    only = sys.argv[1:]
    for name, fn in list(globals().items()):
        if name.startswith('test_') and (not only or name in only):
            fn()
            print('pass', name)
    print('OK')
    shutil.rmtree(TMP, ignore_errors=True)
