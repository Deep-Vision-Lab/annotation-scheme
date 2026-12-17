# Web annotator: reference guide

A browser front end for SAM2.1 / SAM 3 video annotation. The GPU work runs on the PC that runs the server; annotators only need a browser. Installation and a quick start are in the [main README](../README.md). This page describes every feature in detail.

## Run

```bash
cd Annotation-Scheme
python -m uvicorn webapp.server:app --host 127.0.0.1 --port 8000
```

Open http://127.0.0.1:8000. The SAM2.1-Large checkpoint loads in about 3 s.

### From other PCs (HTTPS)

Some networks (a university network, for example) block plain http between PCs. To let other PCs connect, start it this way instead of the command above:

```bash
cd Annotation-Scheme
python -m webapp.serve
```

It serves HTTPS on port 443 (`ANNOT_HTTPS_PORT`) to the network and prints the addresses and the password:
- **Address.** Other PCs open `https://<this PC's IP>`. This PC can use `https://127.0.0.1`. A PC name with an underscore is not allowed in certificates, so other PCs then use the IP. If the IP comes from DHCP, ask IT to keep it fixed.
- **Certificate.** It is self-signed, made on the first start in `webapp_data/https/`, and made again when the IP changes. Each browser warns once ("Your connection isn't private"): **Advanced → Continue to &lt;IP&gt;**.
- **Password.** Every PC but this one needs it. The browser asks once; any user name works. A random one is written to `webapp_data/https/password.txt` on the first start. Edit the file and restart to change it, or set `ANNOT_PASSWORD`.
- **One server.** Run only one server at a time, http or https. Both would use the same data and the GPU.

## The MAD dataset and its metadata DB (optional)

Everything in this section, and in *Publish to the cluster* below, is for the lab's MAD dataset. Without it (no `ANNOT_MAD_ROOT` folder, no `ANNOT_PUBLISH_REMOTE`), the annotator works on any video folder: objects are added by hand, the clip action is picked from a default list (or **+ New action…**), and finished videos are exported on the PC only.

The cluster's AR folder is expected at `../cluster_AR` (rclone mount; `ANNOT_MAD_ROOT` to change it). The default video folder is `cluster_AR/MaintenanceActionDataset` (**MAD dataset** button on the home page).

- **Metadata DB.** `MaintenanceActionDataset/maintenance_dataset.db` is copied to `webapp_data/mad_metadata.db` and refreshed when the file on the mount changes. SQLite is never opened over the mount, and nothing is written to the cluster DB. Videos are matched to rows by `(folder, file stem)`, case-insensitive.
- **Only DB videos.** In the dataset folder, only videos with a metadata row are listed (`ANNOT_ONLY_DB_VIDEOS`). Only the `<Folder>/<video>` level is searched, so `Flow/`, `poses/` and `3D_Poses_DynHaMeR/` are skipped (`ANNOT_VIDEO_DEPTH`). Listing all 8,000 videos takes about 2 s, then it is cached for 60 s.
- **Annotated videos are hidden.** A video counts as annotated if `annotation_path` is set in the metadata DB (907 videos), or if it was finished here. Annotated videos are left out of the list, Continue and Next video. **Show them** on the home page lists them again for checking (`ANNOT_HIDE_ANNOTATED=0` turns hiding off).
- **Pre-filled objects.** The first time a video is opened, its row's tool, device and component become objects. Its `hands` value adds left and right hand objects (2), or one "hands" object (1). The annotator only clicks on them. An object with no mask yet is marked "no mask". It does not block Finish: it is kept as a label (in `info` of annotations.json with `annotated: false`, and in the DB's tool/device/component/hands on Publish) but has no annotations. Delete it if it isn't in the video at all.
- **Clip action.** The objects panel has a *Clip action* select. It is pre-set from the row's `category` (Screw in, Piping, …), and offers the 20 actions in the DB (the same 20 by default without a DB), any action already used here, and **+ New action…**. The line under it shows what the DB lists for the video.
- **Names.** The tool, device and component names come from the DB vocabulary (see Export format).

## Video folder

The home page shows the video folder. Type any folder path and press **Use folder**, or use **MAD dataset**, or **Demo videos** for `demo_data`. Videos are found in the folder and its direct subfolders. Each folder is a collapsible group. The choice is saved. Videos are worked through in sequence, sorted like Windows Explorer (folder by folder; numbers in names compared as numbers, so `GX018604` comes before `GX0186031`). **Start annotating / Continue** opens the first video with work in it that isn't finished (else the first unfinished one), and **Next video ▸** in the annotator opens the next unfinished one in that order.

So the annotator never waits for frames:

- Whenever a video is opened, frames of the next 2 unfinished videos **in sequence** are extracted in the background (`ANNOT_PREFETCH_AHEAD`); on the home page, the video "Continue" opens and the one after it. This runs on its own worker thread, one video at a time in order, and pauses while a video the annotator opened is being extracted. The Next button shows how far the next video is (`Next video ▸ 47%`).
- Frames are written straight into the video's frame folder (no folder rename). A failed extraction is retried up to 3 times, and its error is kept in the `events` (`extract_error`) and `jobs` tables.
- The very next video is also loaded into SAM2 in the background (the open video stays loaded), so after **Next video** the first click takes about 0.3–0.6 s instead of 2.5 s.
- A video's frames are read into SAM2 by 8 threads (2.9 s → 0.9 s for 220 frames) and without holding the GPU lock, so loading one video doesn't block clicks on another.

Measured on the demo folder: opening a prefetched video takes about 10–30 ms; a 5.3K, 200-frame video extracts in 5–7 s in the background.

## Segmentation model: SAM2.1-L or SAM 3

The home page header has **Model for new videos**: SAM2.1-L or SAM 3 (facebook/sam3, 848M parameters). Each browser keeps its own choice. A video takes the chosen model the first time it is opened, and then keeps it. Videos that already had clicks or masks before SAM 3 was added are SAM2.1's.

To redo a video with the other model, use the model menu in the video's header. The clicks are kept and the masks stay as they are, but every object is marked *not propagated*. Press Enter to redo the masks with the new model; Ctrl+Z undoes that, as for any propagation. The export's `info.model` names the model the video was last segmented with, and each switch is logged in the events table.

How SAM 3 runs here (`sam3model.py`):
- Meta's own SAM 3 tracker handles all objects together. A frame clicked for one object becomes a conditioning frame for every object, with the others marked absent, so objects clicked on different frames get lost.
- The annotator therefore runs SAM 3's network under SAM2.1's per-object predictor code, so each object is tracked on its own, as with SAM2.1.
- The prompt encoder gets at most the first 8 and the last 8 clicks of a frame, as in SAM 3's own predictor.
- Weights are the `tracker.*` and vision-backbone tensors of `sam3.pt`.

**Installing SAM 3:**
- The `sam3` package from github.com/facebookresearch/sam3 is in `sam3src/sam3` (SAM License, `sam3src/LICENSE`).
- Its extra dependencies (einops, ftfy, regex, timm, pycocotools, psutil) are in `requirements.txt`.
- Windows has no `triton`, and SAM 3 needs it only for training kernels: `sam3src/stubs/triton` stands in for it. A real triton (Linux) is used instead when installed.
- The weights, `sam3.pt` from the gated Hugging Face repo [facebook/sam3](https://huggingface.co/facebook/sam3), go to `checkpoints/sam3.pt` (`ANNOT_SAM3_CHECKPOINT` to use another path).

**Cost on the RTX 4090:** SAM 3 loads the first time a video needs it, in about 6 s, and both models then stay loaded (about 3 GB). Propagation is about 1.2–2× slower than SAM2.1-L.

## How annotation works

1. **Pick a video.** Frames are extracted once, at 1024 px on the long side, into `webapp_data/videos/<id>/frames`. SAM2 then keeps the video loaded on the GPU.
2. **Check the objects and the clip action.** Objects listed in the metadata DB are already created. Add any that are missing with these keys:
   - `1` tool
   - `2` device
   - `3` left hand
   - `4` right hand
   - `5` component (a part of a tool or device)

   Pick names from the searchable list, which holds the DB vocabulary. A new name is added to the vocabulary. If the video already has a left hand, `3` selects it; press `3` again to add another. Each object keeps one id and one name for the whole video.
3. **Click on the object.**
   - **Left-click** adds an include point.
   - **Right-click** adds an exclude point. Use it on background the mask has spilled into, so SAM2 knows where the object ends. **Shift+click** also adds an exclude point.
   - Click a point again to remove it.
   - Every click returns a new mask, in about 7 ms after the frame's first click.
   - Use the mouse wheel to zoom in (up to 8×), middle-drag to pan, and `0` to reset the view, so exclude points can go right on the edge.
4. **Propagate** with `Enter`. Only objects with changed points are written. Propagation runs forward from the earliest changed frame to the end, then backward to the previous prompt frame. It takes about 80 ms per frame for 4 objects on the RTX 4090, and the timeline shows its progress. `Shift+Enter` propagates forward only.
5. **Review.** Flags (lost, area jump, shape jump, stray piece, weak) are grouped into issues.
   - **Fix** an issue by going to it and adding include/exclude points, then pressing `Enter`.
   - **Dismiss** an issue if it is a false alarm.
   - **Accept to here** (`A`) accepts every frame from the start to the playhead, issues included. Open issues that lie wholly in that range are dismissed.
   - **Accept all** does the same for the whole video.
   - **Accept all clean** is the only one that follows the flags: it accepts every frame except those inside an open issue.
   - Each of them is one undo step. If a later propagation changes an accepted frame (IoU < 0.95), that frame goes back to review.
6. **Finish video.** This writes the video's folder in the MAD-DetectionSegmentation layout (see below), hides the video from the list, and opens the next unfinished video. The checks run first. The files are then written in the background while you work on the next video, and a message says when they are saved. If saving fails, the video goes back to the list with an error message; a save interrupted by a server restart does the same. Tick **Save vis** first to also write `vis/` for this video; the box is cleared on every video. **Next video ▸** moves on without finishing; the work so far stays saved. Finish is allowed only when all of these hold:
   - the clip has an action
   - every object has a name (an object with no mask is allowed; it stays a label without annotations)
   - nothing is left to propagate

   If some frames are not accepted, Finish asks whether to accept them and finish. Frames can be unaccepted because they were skipped by "Accept all clean", or because a later propagation changed their masks.
7. **Checking finished videos.** The **Annotated** tab on the home page lists the videos of the folder finished here, newest first, with three frames of each drawn with their masks. Filters: *Not on the cluster yet* (also reached with **Check them** next to Publish), *Changed, not saved*, *On the cluster*, *All*, and a search box. **Check ▸** opens the video in the annotator with all its masks; a blue bar says it is a finished video. Correct it like any video. The changes are kept as you make them, but the video's saved files change only when you press **Finish video** again, which then opens the next video of the list (**Next annotated ▸** skips without saving). A corrected video stays hidden from annotators; until it is finished again it shows "Changed, not saved". Finishing it again makes it wait for the next Publish. Below them, the list has every other video the metadata DB lists as annotated (`annotation_path` set: the old scheme, or published from another folder), by folder (filter *Annotated before*). Their pictures are drawn from their `annotations.json` and `images/` on the cluster. They are read with rclone, not through the mount: the first look takes about 9 s per video. **View** looks through the annotated frames without opening the annotator.

   **Check ▸** on such a video loads its annotation in and opens it like a video finished here:
   - its `annotations.json` becomes objects and masks. Old annotations have no instance ids, so annotations of one category are split into objects by position: two hands become left and right hand.
   - names follow the DB: an old name equal to a DB value takes the DB spelling. A kind with one object takes the DB value, for example Washer → Washing Machine. Other names are kept; an old "None" should be renamed.
   - every frame counts as reviewed, and the video is *On the cluster*. The video folder switches to the MAD dataset if needed.
   - a click on a loaded mask corrects that mask: SAM2 gets the mask first, then the click. Removing the click brings the loaded mask back. Propagating re-tracks the object through the video from the corrected frame, and frames that changed go back to review (`Ctrl+Z` undoes it).
   - **Finish video** writes the video to its existing folder name (`v<old N>_<stem>`), so Publish replaces the earlier annotation on the cluster instead of adding a second folder. Before the first replacement, Publish copies the old folder to `MAD-DetectionSegmentation_backup/<Folder>/<v.._stem>_<date>_<time>`. The DB's `annotation_path` stays the same.

   A small copy of the polygons and the list pictures stay in `webapp_data/old_ann`. The frames are dropped again beyond `ANNOT_OLD_CACHE_MB`.

Everything is undoable with `Ctrl+Z`: points, boxes, new and deleted objects, renames, accept, dismiss, and whole propagations (the previous masks are restored). Every action is saved to SQLite (`webapp_data/annotator.db`) when it happens.

## Export format

The export has the same layout and format as the existing `cluster_AR/MAD-DetectionSegmentation`, so the scripts in `MAD-PREPROCESS/dataset_utils` read it unchanged. It is written locally:

```
webapp_data/export/MAD-DetectionSegmentation/<Folder>/v<db id>_<stem>/
    annotations.json
    images/<stem>_<frame:05d>.jpg     annotated frames only, 640 px wide (640 x 360 for 16:9)
    vis/<stem>_<frame:05d>.jpg        the same frames with the masks drawn (only with "Save vis")
```

Finishing writes only to this PC. Publishing to the cluster is a separate step.

## Publish to the cluster

When finished videos are waiting, the home page shows **Publish to cluster…**.

1. **Check.** It first checks every waiting video against the cluster and lists what will happen. Nothing is written in this step. A video is skipped, with the reason, if:
   - it has no metadata row
   - the export is missing or empty
   - the DB already has a different `annotation_path` for it
   - the cluster already has another folder for the same video (any `v<N>_<stem>`), or a folder with this name that wasn't published from here
2. **Copy the folders.** Each video folder goes to `MAD-DetectionSegmentation/<Folder>/v<db id>_<stem>/`. rclone `sync` checks size and hash. The cluster folder ends up exactly like the local one, so publishing again after a new Finish replaces it.
3. **Update the DB.**
   - The DB is backed up on the cluster (`maintenance_dataset.db.bak_<date>_<time>`, the same naming as the MAD-PREPROCESS scripts) and in `webapp_data/publish/backups/`.
   - `annotation_path` is set for each video. If the box is ticked, the labels where the annotation differs are also written: action → `category`, `tool`, `device`, `component`, `hands`. A kind with several annotated objects keeps its DB value, because the column holds one name.
   - The result must pass SQLite's integrity check. If the DB changed on the cluster since the check in step 1, nothing is uploaded.
   - After the upload, the DB is downloaded again and compared.

If the DB step fails, the folders are already on the cluster and the DB is unchanged. Pressing Publish again finishes it.

**Deleted videos.** In the annotator, **Delete video** removes a video that is corrupted, not egocentric, or unusable for another reason. You give the reason in a dialog. The video is hidden at once and never offered again, and the next video opens; a finished one being checked opens the next annotated video. **Undo** is in the message that follows, and each deletion has **Keep it** in the Publish list. At the next Publish, deleted videos of the MAD dataset are listed under *Deleted videos*:
- their rows are removed from `maintenance_dataset.db`, in the same DB update, so the DB backup covers them
- then the video file is **deleted from the cluster for good**; derived data (`Flow/`, `poses/`, …) is not touched
- if the row had an `annotation_path`, that annotation folder is moved, not deleted, to `MAD-DetectionSegmentation_backup/<Folder>/<v.._stem>_deleted_<date>_<time>`

The row goes first, so the DB never lists a file that is gone. If deleting the file fails, the next Publish tries again. After Publish a deletion can't be undone. A video outside the MAD dataset has nothing on the cluster, so Delete only hides it.

**Publishing runs in the background.** After you confirm, the dialog closes and annotating can go on:
- An indicator at the top right, on the video list and in the annotator, shows the progress (`Publishing 3/12`), then `✓ Published 12` or `⚠ Publish failed`. Click it for the details. Once you've seen the result, the indicator goes away.
- Publishing runs on its own worker thread, so it never delays propagation, Finish or frame extraction.
- A video can't be finished again while it is being published.
- After a page reload, a running publish shows up again.
- Keep the server running until the publish is done.

**Why rclone directly and not the mount.** The mount (`rclone mount ... --vfs-cache-mode full`) does upload files written into `cluster_AR`, but in the background, a few seconds after each file is closed. Until then they exist only in rclone's local cache. If the mount stops or the PC sleeps first, they are uploaded the next time the mount starts. A copy into the mount therefore doesn't prove anything is on the cluster yet, and SQLite must not be written over it at all. Publish calls `rclone` (`ANNOT_RCLONE`, default `rclone` on PATH, else `C:\rclone\rclone.exe`) against the cluster's AR folder (`ANNOT_PUBLISH_REMOTE`, an rclone remote path such as `cluster:/groups/<group>/AR`), and each call returns only once the files are on the cluster. Publish is hidden while `ANNOT_PUBLISH_REMOTE` is empty.

**`add_annotation_path_column.py` on the cluster clears the whole `annotation_path` column and rebuilds it from only 6 folders** (Attach, Hammering, Measuring, Piping, Plug, Screw). Running it after publishing would erase the paths of videos published under Click, Cover, Cut, Lift, OpenClose or PickTool. Add those folders to `CATEGORY_FOLDERS` in `detseg_common.py` first.

- **COCO keys.** `images`, `annotations` and `categories`, as before, plus an `info` block. Image and annotation ids start at 0 in each video. Each annotation has `id, image_id, category_id, bbox, area, iscrowd, segmentation`.
- **Segmentation.** Polygons as lists of `[x, y]` points, as in the old files. RLE is available with `/api/v/<id>/export.json?fmt=rle`. `area` is the mask area; the old files used the bbox area.
- **Categories.** Names come from the metadata DB, so the JSON and the DB use the same labels. The list is in `webapp/mad_categories.json`:
  - built on first run from the DB's `tool`, `device` and `component` columns, most common first
  - when a name has several spellings, the most common one is used
  - ids never change: a new name gets the next id
  - **hands are category 10 "hands"** (supercategory `TOOL`), as before, with one annotation per hand
- **Fields added on top of the old format** (old readers ignore them):
  - each annotation: `instance_id`, the same object across the video
  - hand annotations: `hand_side` (`left`/`right`)
  - `info`: `video_path` as in the DB, `db_id`, `action`, the `tool`/`device`/`component` names, `hands`, the list of `objects`, fps, frame count and source size

## Settings

These are in `webapp/config.py` and can be overridden with environment variables, or with lines `ANNOT_NAME=value` in `annot.env` at the repository root (copy `annot.env.example`; real environment variables win):

| Variable | Default | Meaning |
|---|---|---|
| `ANNOT_ENV_FILE` | `annot.env` | The settings file read at startup |
| `ANNOT_MAD_ROOT` | `../cluster_AR` | Cluster AR folder (dataset, metadata DB) |
| `ANNOT_VIDEO_ROOT` | the MAD dataset (else `demo_data`) | Default video folder (the one chosen on the home page wins) |
| `ANNOT_HIDE_ANNOTATED` | `1` | Hide annotated videos from the list, Continue and Next |
| `ANNOT_ONLY_DB_VIDEOS` | `1` | In the dataset folder, list only videos with a metadata row |
| `ANNOT_VIDEO_DEPTH` | `2` | Folder levels searched for videos |
| `ANNOT_EXPORT_WIDTH` | `640` | Width of exported frames |
| `ANNOT_RCLONE` | `rclone` on PATH, else `C:\rclone\rclone.exe` | rclone used by Publish |
| `ANNOT_PUBLISH_REMOTE` | empty (Publish off) | Cluster AR folder for Publish, as an rclone path (a local folder works for tests) |
| `ANNOT_CLUSTER_REMOTE` | `ANNOT_PUBLISH_REMOTE` | Where the annotations already in the DB are read from (Annotated list, viewer) |
| `ANNOT_OLD_CACHE_MB` | `300` | Frames of viewed DB annotations kept in `webapp_data/old_ann` |
| `ANNOT_PREFETCH_AHEAD` | `2` | Upcoming videos extracted in the background |
| `ANNOT_DATA_DIR` | `webapp_data` | Frames, database, exports |
| `ANNOT_MODEL` | `l` | SAM2.1 size: t, s, b, l |
| `ANNOT_SEG_MODEL` | `sam2` | Model for new videos until a home page chooses one (`sam2` or `sam3`) |
| `ANNOT_SAM3_CHECKPOINT` | `checkpoints/sam3.pt` | SAM 3 weights (facebook/sam3) |
| `ANNOT_SHEET` | empty | Default segments sheet (Google Sheets id) for Drive workflow folders |
| `ANNOT_SEGMENT_DEST` | empty | Drive folder id that finished workflow segments are uploaded to |
| `ANNOT_HTTPS_PORT`, `ANNOT_PASSWORD` | `443`, random | `python -m webapp.serve` port and password |
| `ANNOT_BF16` | `1` | bf16 autocast + TF32 |
| `ANNOT_MAX_SESSIONS` | `2` | Videos kept loaded on the GPU |

The flag thresholds are in `config.FLAGS`.

## Files

| File | Contents |
|---|---|
| `server.py` | HTTP API (FastAPI), password check |
| `serve.py` | HTTPS for other PCs: certificate, password, uvicorn on port 443 |
| `engine.py` | SAM2.1 / SAM 3 sessions, each video's model, frame extraction, propagation with snapshots for undo, flags, COCO export |
| `sam3model.py` | SAM 3's tracker under SAM2.1's per-object predictor code; weights from `sam3.pt` |
| `mad.py` | Metadata DB (local copy), category vocabulary, matching videos to rows |
| `publish.py` | Publish to the cluster (rclone): folders, DB backup and update |
| `oldann.py` | Annotations already in the DB: download (rclone), compact cache, list pictures, viewer frames, loading them in as masks |
| `mad_categories.json` | Category ids (generated from the DB, then only appended to) |
| `drive.py` | Google Drive folders as video sources (rclone): listing, download, upload of annotations |
| `sheet.py` | The segments sheet (Google Sheets, read as .xlsx) for Drive workflow videos |
| `segments.py` | Workflow videos split into action segments: frame-exact cutting, labels, destinations |
| `masks.py` | RLE, polygons, flags |
| `db.py` | SQLite schema |
| `static/` | The browser app |

SAM2 is built with `add_all_frames_to_correct_as_cond=true`. Without it, a correction on an already tracked frame is overwritten by the next propagation.
