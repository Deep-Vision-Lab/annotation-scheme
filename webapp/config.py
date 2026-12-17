"""Settings for the web annotator. Override any of them with environment variables (ANNOT_*), or put them in
`annot.env` next to this repo's README (one `ANNOT_NAME=value` per line; not in git). Real environment variables win."""
import os
import shutil

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))          # Annotation-Scheme/
ENV_FILE = os.environ.get('ANNOT_ENV_FILE', os.path.join(ROOT, 'annot.env'))


def _load_env_file(path):
    if not os.path.isfile(path):
        return
    with open(path, encoding='utf-8-sig') as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith('#') or '=' not in line:
                continue
            k, v = line.split('=', 1)
            v = v.split(' #', 1)[0].split('\t#', 1)[0]          # a comment after the value
            os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


_load_env_file(ENV_FILE)
SAM2_DIR = os.path.join(ROOT, 'segmentanything')

# The cluster's AR folder (rclone mount): videos, the maintenance-action metadata DB, existing annotations.
MAD_ROOT = os.environ.get('ANNOT_MAD_ROOT', os.path.join(os.path.dirname(ROOT), 'cluster_AR'))
MAD_DATASET = os.path.join(MAD_ROOT, 'MaintenanceActionDataset')
MAD_DB = os.environ.get('ANNOT_MAD_DB', os.path.join(MAD_DATASET, 'maintenance_dataset.db'))
# Folder of videos to annotate. This is the default; the folder chosen in the browser is stored in the database.
DEMO_VIDEO_ROOT = os.path.join(ROOT, 'demo_data')
VIDEO_ROOT = os.environ.get('ANNOT_VIDEO_ROOT', MAD_DATASET if os.path.isdir(MAD_DATASET) else DEMO_VIDEO_ROOT)
# Annotated videos (annotation_path set in the metadata DB, or finished here) are hidden from the video list
# and never come up in Continue / Next video. The home page can show them again for checking.
HIDE_ANNOTATED = os.environ.get('ANNOT_HIDE_ANNOTATED', '1') == '1'
# In the MAD dataset folder, list only videos that have a row in the metadata DB (1358 files on disk have none:
# no action label, no objects to pre-fill, nothing to register the annotation against).
ONLY_DB_VIDEOS = os.environ.get('ANNOT_ONLY_DB_VIDEOS', '1') == '1'
# Folder levels searched for videos: 2 = <root>/<video> and <root>/<Folder>/<video>, as in MaintenanceActionDataset.
VIDEO_DEPTH = int(os.environ.get('ANNOT_VIDEO_DEPTH', '2'))
# While one video is annotated, frames of the next videos in the folder are extracted in the background.
PREFETCH_AHEAD = int(os.environ.get('ANNOT_PREFETCH_AHEAD', '2'))
# Threads that read a video's frames into SAM2 (2.9 s -> 0.9 s for 220 frames on this machine).
LOAD_THREADS = 8
DATA_DIR = os.environ.get('ANNOT_DATA_DIR', os.path.join(ROOT, 'webapp_data'))
# Serving to other PCs (python -m webapp.serve): HTTPS on this port (the university network blocks plain http
# between PCs), and a password asked of every PC but this one. serve.py sets PASSWORD; None = no password.
HTTPS_PORT = int(os.environ.get('ANNOT_HTTPS_PORT', '443'))
PASSWORD = os.environ.get('ANNOT_PASSWORD') or None
DB_PATH = os.path.join(DATA_DIR, 'annotator.db')
EXPORT_DIR = os.path.join(DATA_DIR, 'export')
VIDEO_EXTS = ('.mp4', '.mov', '.avi', '.mkv')

# SAM2 model: t | s | b | l. Large in bf16 measured 81 ms/frame for 4 objects on an RTX 4090.
MODEL = os.environ.get('ANNOT_MODEL', 'l')
MODELS = {
    't': ('configs/sam2.1/sam2.1_hiera_t.yaml', 'sam2.1_hiera_tiny.pt'),
    's': ('configs/sam2.1/sam2.1_hiera_s.yaml', 'sam2.1_hiera_small.pt'),
    'b': ('configs/sam2.1/sam2.1_hiera_b+.yaml', 'sam2.1_hiera_base_plus.pt'),
    'l': ('configs/sam2.1/sam2.1_hiera_l.yaml', 'sam2.1_hiera_large.pt'),
}
BF16 = os.environ.get('ANNOT_BF16', '1') == '1'
# Segmentation models an annotator can choose on the home page; each video remembers the one it was opened with.
# 'sam3' is SAM 3's tracker (facebook/sam3, 848M parameters) run per object like SAM2.1 (see sam3model.py).
SEG_MODELS = {'sam2': 'SAM2.1-L', 'sam3': 'SAM 3'}
DEFAULT_SEG_MODEL = os.environ.get('ANNOT_SEG_MODEL', 'sam2')
SAM3_SRC = os.path.join(ROOT, 'sam3src')                    # facebookresearch/sam3's `sam3` package
SAM3_STUBS = os.path.join(SAM3_SRC, 'stubs')               # a stand-in `triton` for Windows (see sam3model.py)
SAM3_DEPS = os.path.join(SAM3_SRC, '_deps')                 # optional: extra packages installed with pip --target
SAM3_CHECKPOINT = os.environ.get('ANNOT_SAM3_CHECKPOINT', os.path.join(ROOT, 'checkpoints', 'sam3.pt'))

# Frames are extracted once per video at this size (long side, px). SAM2 works at 1024 internally,
# so a larger working size adds nothing. Masks are scaled to the original resolution on export.
WORK_LONG_SIDE = int(os.environ.get('ANNOT_WORK_LONG_SIDE', '1024'))
JPEG_QUALITY = 88
# Videos kept loaded on the GPU at once (each 220-frame video takes about 2.8 GB of frames).
MAX_SESSIONS = int(os.environ.get('ANNOT_MAX_SESSIONS', '2'))
# Above this many frames, video frames are kept in CPU memory instead of on the GPU.
OFFLOAD_FRAMES_ABOVE = 400

# Review flags. Area thresholds are for a 960 x 540 frame and scale with the working size.
FLAGS = {
    'lost_min_prev_area': 400,      # mask vanished, previous frame had more than this
    'area_jump_ratio': 1.6,         # area changed by more than 60% in one frame ...
    'area_jump_min_area': 1500,     # ... for objects larger than this
    'shape_jump_iou': 0.6,          # IoU with previous frame below this ...
    'shape_jump_min_area': 8000,    # ... for objects larger than this (thin tools move too much)
    'stray_min_area': 150,          # detached piece at least this big ...
    'stray_dist_frac': 0.25,        # ... further than this fraction of the frame width from the main piece
    'weak_logit': 2.0,              # SAM2 object-presence logit below this
    'group_gap': 3,                 # flagged frames at most this far apart form one issue
}
FLAG_REF_PIXELS = 960 * 540
# After a re-propagation, an accepted frame goes back to review when any changed mask moved this much.
REVIEW_RESET_IOU = 0.95

# Export ("Finish video"), in the layout of MAD-DetectionSegmentation:
#   <EXPORT_DIR>/MAD-DetectionSegmentation/<Folder>/v<db id>_<stem>/{annotations.json, images/, vis/}
# Frames are saved EXPORT_WIDTH px wide (640 x 360 for 16:9, as the old scheme); the height follows the
# video's aspect ratio. Categories come from the metadata DB vocabulary (see mad.py).
EXPORT_IMAGES = os.environ.get('ANNOT_EXPORT_IMAGES', '1') == '1'
EXPORT_WIDTH = int(os.environ.get('ANNOT_EXPORT_WIDTH', '640'))
OBJECT_KINDS = ('TOOL', 'DEVICE', 'COMPONENT', 'HAND')

# Publish (copy finished exports to the cluster and register them in the metadata DB). It talks to the cluster
# with rclone directly, not through the mount: the mount (--vfs-cache-mode full) uploads in the background
# after a file is closed, so a finished copy there says nothing about the cluster. rclone copy returns only once
# the files are on the cluster, verified by size and hash. ANNOT_PUBLISH_REMOTE may also be a local folder (tests).
RCLONE = os.environ.get('ANNOT_RCLONE') or next(
    (p for p in (shutil.which('rclone'), r'C:\rclone\rclone.exe') if p and os.path.isfile(p)), 'rclone')
# Empty (the default) turns Publish off: finished videos are only exported on this PC.
PUBLISH_REMOTE = os.environ.get('ANNOT_PUBLISH_REMOTE', '')
PUBLISH_DB = 'MaintenanceActionDataset/maintenance_dataset.db'      # relative to PUBLISH_REMOTE
# Annotations already in the DB (annotation_path) are read from here with rclone, also not through the mount
# (its cache is on C:). Each viewed video's images are cached in <DATA_DIR>/old_ann, at most OLD_CACHE_MB in all.
CLUSTER_REMOTE = os.environ.get('ANNOT_CLUSTER_REMOTE', PUBLISH_REMOTE)
OLD_CACHE_MB = int(os.environ.get('ANNOT_OLD_CACHE_MB', '300'))
PUBLISH_ANN_ROOT = 'MAD-DetectionSegmentation'
# Before a corrected old annotation replaces its folder on the cluster the first time, the old folder is copied
# to <PUBLISH_BACKUP_ROOT>/<Folder>/<v.._stem>_<date>_<time> (outside MAD-DetectionSegmentation, which scripts walk).
PUBLISH_BACKUP_ROOT = 'MAD-DetectionSegmentation_backup'
# Google Drive folders as video sources (drive.py). A Drive folder link pasted as the video folder is listed with
# rclone; each video is downloaded to <DRIVE_DIR>/videos/<folder name>_<id>/ when opened (and ahead, like frame
# extraction), and its annotation is uploaded back on Finish, to <the video's folder>/annotations/<stem>/.
# The Google login (rclone remote DRIVE_REMOTE, made once with `rclone config create`) is kept in DRIVE_CONF.
DRIVE_DIR = os.environ.get('ANNOT_DRIVE_DIR', os.path.join(DATA_DIR, 'drive'))
DRIVE_CONF = os.environ.get('ANNOT_DRIVE_CONF', os.path.join(DRIVE_DIR, 'rclone.conf'))
DRIVE_REMOTE = os.environ.get('ANNOT_DRIVE_REMOTE', 'gdrive')
DRIVE_ANN_FOLDER = 'annotations'
DRIVE_LIST_TTL = 300          # seconds before a Drive folder is listed again (in the background)
# Workflow videos on Drive are annotated action by action: the segments come from a Google Sheet (one row per
# action, tab "Annotations"), each is cut into its own clip under <source>/_segments/, and a finished segment is
# uploaded to SEGMENT_DEST_ID (Workflows/Annotations) as <Group>/<video>/<NN>_<Action>_<Component>_<UID>/.
# Both empty by default: the sheet link is then pasted on the home page, and segments are not uploaded.
SHEET_DEFAULT = os.environ.get('ANNOT_SHEET', '')
SEGMENT_DEST_ID = os.environ.get('ANNOT_SEGMENT_DEST', '')
SEGMENT_DEST_NAME = 'Workflows/Annotations'       # how the destination is named on the page
SEGMENT_DIR = '_segments'
PALETTE = ['#22d3ee', '#f052c8', '#a78bfa', '#a3e635', '#fbbf24', '#38bdf8', '#fb7185', '#34d399',
           '#e879f9', '#facc15', '#60a5fa', '#f97316']
