"""sheet.py: reading the segments sheet. Run from Annotation-Scheme: ..\\.venv\\Scripts\\python.exe -m tests.test_sheet"""
import os
import shutil
import tempfile

TMP = tempfile.mkdtemp(prefix='sheet_test_')
FAKE = os.path.join(TMP, 'fake')
os.makedirs(FAKE)
os.environ['ANNOT_DATA_DIR'] = os.path.join(TMP, 'data')
os.environ['ANNOT_DRIVE_DIR'] = os.path.join(TMP, 'drive')
os.environ['ANNOT_DRIVE_FAKE_ROOT'] = FAKE

from webapp import db, sheet  # noqa: E402
from tests.xlsx_fixture import write_xlsx  # noqa: E402

FIXTURE = os.path.join(os.path.dirname(__file__), 'data', 'segments.xlsx')
HEAD = ['Group', 'Video Name', 'Video ID', 'Action #', 'Action', 'Hands', 'Tool', 'Component', 'Start (s)', 'End (s)',
        'Start Frame', 'End Frame', 'FPS', 'Notes', 'Action UID']


def row(uid, start, end, **kw):
    d = {'Group': 'G', 'Video Name': 'V.MP4', 'Video ID': 'vid1', 'Action #': '1.0', 'Action': 'Remove', 'Hands': '2.0',
         'Tool': 'None (hands only)', 'Component': 'Fan', 'Start (s)': start, 'End (s)': end, 'Start Frame': None,
         'End Frame': None, 'FPS': '29.97', 'Notes': None, 'Action UID': uid}
    d.update(kw)
    return [d[h] for h in HEAD]


def real():
    return sheet.segments(sheet.parse_xlsx(FIXTURE)['Annotations'])


def test_real_sheet():
    segs = real()
    assert len(segs) == 79, len(segs)
    s = next(x for x in segs if x['uid'] == 'sk3w1xfdh6tt')
    assert (s['index'], s['action'], s['component'], s['tool'], s['hands']) == (2, 'Remove', 'Front cover', '', 2), s
    assert (s['start_f'], s['end_f'], s['group'], s['video_id']) == (444, 772, 'Ronen_Sivan', '17VrZG0ecxkwgGl83tBKOOgds8oYnMcUZ')
    assert all(x['start_f'] == x['sheet_start_f'] and x['end_f'] == x['sheet_end_f'] for x in segs)
    assert not any(x['problem'] for x in segs)
    assert next(x for x in segs if x['uid'] == 'b1sb93tiei0p')['tool'] == 'Wire cutter'


def test_problem_rows():
    p = os.path.join(TMP, 'p.xlsx')
    write_xlsx(p, {'Annotations': [HEAD, row('a', '5', '3'), row('', '1', '2'), row('c', None, '2'), row('d', '1', '2')]})
    segs = sheet.segments(sheet.parse_xlsx(p)['Annotations'])
    assert [s['uid'] for s in segs] == ['a', 'c', 'd'], segs        # a row without UID is dropped
    by = {s['uid']: s for s in segs}
    assert by['a']['problem'] and by['c']['problem'] and not by['d']['problem']


def test_uid_problems():
    # copy-pasted rows share a UID; a UID goes into file and Drive paths, so only letters, digits, - and _ are kept
    p = os.path.join(TMP, 'u.xlsx')
    write_xlsx(p, {'Annotations': [HEAD, row('dup1', '1', '2'), row('ok_1-a', '1', '2'), row('DUP1', '3', '4'),
                                   row('x/..', '1', '2'), row('a b', '1', '2')]})
    by = {s['uid']: s for s in sheet.segments(sheet.parse_xlsx(p)['Annotations'])}
    assert by['dup1']['problem'] == by['DUP1']['problem'] == 'Action UID used by another row', by
    assert not by['ok_1-a']['problem'], by['ok_1-a']
    for bad in ('x/..', 'a b'):
        assert by[bad]['problem'] == 'Action UID may only have letters, digits, - and _', by[bad]
        assert by[bad]['start_f'] is None


def test_missing_column_error():
    p = os.path.join(TMP, 'm.xlsx')
    write_xlsx(p, {'Annotations': [HEAD[:-1], row('a', '1', '2')[:-1]]})
    try:
        sheet.segments(sheet.parse_xlsx(p)['Annotations'])
    except sheet.SheetError as e:
        assert 'Action UID' in str(e), e
    else:
        raise AssertionError('no SheetError')


def test_match():
    files = [{'rel': 'GX013682.MP4', 'id': '17VrZG0ecxkwgGl83tBKOOgds8oYnMcUZ'}, {'rel': 'GX013695.MP4', 'id': 'zz'}]
    pairs, unseg = sheet.match(real(), files)
    assert [s['index'] for s, _ in pairs] == [1, 2, 3, 4] and {r for _, r in pairs} == {'GX013682.MP4'}
    assert unseg == ['GX013695.MP4'], unseg


def test_match_by_name():
    files = [{'rel': 'Sub/GX013682.MP4', 'id': None}, {'rel': 'GX013695.MP4', 'id': None}]
    pairs, unseg = sheet.match(real(), files)
    assert [s['index'] for s, _ in pairs] == [1, 2, 3, 4] and {r for _, r in pairs} == {'Sub/GX013682.MP4'}
    assert unseg == ['GX013695.MP4']


def test_sheet_id():
    assert sheet.sheet_id('https://docs.google.com/spreadsheets/d/1AbCdEfGhIjKlMnOpQrStUvWxYz0123456789_-xyzQ/edit?usp=sharing') \
        == '1AbCdEfGhIjKlMnOpQrStUvWxYz0123456789_-xyzQ'
    assert sheet.sheet_id('1AbCdEfGhIjKlMnOpQrStUvWxYz0123456789_-xyzQ') == '1AbCdEfGhIjKlMnOpQrStUvWxYz0123456789_-xyzQ'
    try:
        sheet.sheet_id('https://example.com/x')
    except sheet.SheetError:
        pass
    else:
        raise AssertionError('bad link accepted')


def test_load_keeps_last_copy():
    db.init()
    shutil.copy(FIXTURE, os.path.join(FAKE, 'S1.xlsx'))
    assert len(sheet.load('S1', fresh=True)) == 79
    with open(os.path.join(FAKE, 'S1.xlsx'), 'wb') as fh:
        fh.write(b'garbage')
    assert len(sheet.load('S1', fresh=True)) == 79
    try:
        sheet.load('NOPE', fresh=True)
    except sheet.SheetError:
        pass
    else:
        raise AssertionError('unreadable sheet without a copy must raise')


if __name__ == '__main__':
    for name, fn in list(globals().items()):
        if name.startswith('test_'):
            fn()
            print('pass', name)
    shutil.rmtree(TMP, ignore_errors=True)
    print('OK')
