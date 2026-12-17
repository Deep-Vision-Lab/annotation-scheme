"""Mask helpers: COCO RLE (uncompressed counts, column-major), polygons, boxes and review flags."""
import math

import cv2
import numpy as np

from . import config


# ---------------------------------------------------------------- RLE
def rle_encode(mask):
    """Bool HxW -> COCO uncompressed RLE {'size': [h, w], 'counts': [...]}. Counts start with zeros."""
    h, w = mask.shape
    p = np.asarray(mask, dtype=np.uint8).ravel(order='F')
    change = np.flatnonzero(p[1:] != p[:-1]) + 1
    bounds = np.concatenate(([0], change, [p.size]))
    counts = np.diff(bounds).tolist()
    if p.size and p[0] == 1:
        counts = [0] + counts
    return {'size': [h, w], 'counts': counts}


def rle_decode(rle):
    h, w = rle['size']
    counts = rle['counts']
    vals = np.repeat(np.arange(len(counts)) % 2, counts).astype(bool)
    if vals.size < h * w:
        vals = np.concatenate((vals, np.zeros(h * w - vals.size, bool)))
    return vals.reshape((w, h)).T


# ---------------------------------------------------------------- geometry
def polygons(mask, min_area=30, eps=1.0):
    """Outer contours as flat [x1, y1, x2, y2, ...] lists (COCO polygon format)."""
    cs, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = []
    for c in cs:
        if cv2.contourArea(c) < min_area:
            continue
        c = cv2.approxPolyDP(c, eps, True).reshape(-1, 2)
        if len(c) >= 3:
            out.append(c.flatten().astype(int).tolist())
    return out


def bbox(mask):
    ys, xs = np.nonzero(mask)
    if not len(xs):
        return None
    return [int(xs.min()), int(ys.min()), int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1)]


def iou(a, b):
    inter = np.logical_and(a, b).sum()
    uni = np.logical_or(a, b).sum()
    return float(inter / uni) if uni else 1.0


def describe(mask, score):
    """Everything stored for one object on one frame."""
    area = int(mask.sum())
    return {'score': round(float(score), 2), 'area': area, 'bbox': bbox(mask) if area else None,
            'polys': polygons(mask) if area else [], 'rle': rle_encode(mask)}


# ---------------------------------------------------------------- flags
def _pieces(polys):
    out = []
    for poly in polys or []:
        c = np.array(poly, np.int32).reshape(-1, 1, 2)
        m = cv2.moments(c)
        if m['m00'] > 0:
            out.append((cv2.contourArea(c), m['m10'] / m['m00'], m['m01'] / m['m00']))
    return sorted(out, reverse=True)


def frame_flags(cur, prev, prev_iou, w, h):
    """Flags for one object on one frame. cur/prev: dicts with score, area, polys (prev may be None)."""
    F = config.FLAGS
    k = (w * h) / config.FLAG_REF_PIXELS
    why = []
    a, pa = cur['area'], (prev['area'] if prev else None)
    if prev and pa > F['lost_min_prev_area'] * k and a == 0:
        why.append('lost')
    if prev and a and pa and max(a, pa) > F['area_jump_min_area'] * k and max(a, pa) / min(a, pa) > F['area_jump_ratio']:
        why.append('area jump')
    if prev and prev_iou is not None and a > F['shape_jump_min_area'] * k and prev_iou < F['shape_jump_iou']:
        why.append('shape jump')
    ps = _pieces(cur['polys'])
    if len(ps) > 1:
        _, cx, cy = ps[0]
        if any(pa_ >= F['stray_min_area'] * k and math.hypot(x - cx, y - cy) > F['stray_dist_frac'] * w for pa_, x, y in ps[1:]):
            why.append('stray piece')
    if a and cur['score'] < F['weak_logit']:
        why.append('weak')
    return why


def group_issues(flagged, obj_id):
    """flagged: sorted list of (frame, [why]) for one object -> issues (runs of nearby frames)."""
    gap = config.FLAGS['group_gap']
    issues, run = [], []
    for f, why in flagged:
        if run and f - run[-1][0] > gap:
            issues.append(run)
            run = []
        run.append((f, why))
    if run:
        issues.append(run)
    return [{'o': obj_id, 'from': r[0][0], 'to': r[-1][0], 'n': len(r),
             'frames': [f for f, _ in r], 'why': sorted({w for _, ws in r for w in ws})} for r in issues]
