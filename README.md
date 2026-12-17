<div align="center">

# MAD Annotation Scheme

**Click-based video segmentation in the browser, powered by SAM 2.1 and SAM 3**

Click on an object once. The model tracks it through the whole video. You review the frames it flags, fix them with a few clicks, and export COCO annotations.

[![Version](https://img.shields.io/badge/version-1.1.0-orange.svg)](https://github.com/Deep-Vision-Lab/annotation-scheme/releases)
[![Python](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-CUDA-ee4c2c.svg)](https://pytorch.org/)
[![Models](https://img.shields.io/badge/models-SAM%202.1%20%7C%20SAM%203-7b61ff.svg)](#segmentation-models)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25305891.svg)](https://doi.org/10.5281/zenodo.25305891)

<img src="assets/web/tracking.webp" width="560" alt="A plier and a right hand tracked through a video">

</div>

---

## Contents

- [What's new in v1.1.0](#whats-new-in-v110)
- [Features](#features)
- [Requirements](#requirements)
- [Installation](#installation)
- [Run the annotator](#run-the-annotator)
- [Annotating a video, step by step](#annotating-a-video-step-by-step)
- [Keyboard shortcuts](#keyboard-shortcuts)
- [Output format](#output-format)
- [Segmentation models](#segmentation-models)
- [Configuration](#configuration)
- [Troubleshooting](#troubleshooting)
- [Project structure](#project-structure)
- [Previous version (v1.0)](#previous-version-v10)
- [Citation](#citation)

## What's new in v1.1.0

Version 1.0 was a desktop tool built on OpenCV windows. Version 1.1.0 replaces it with a **web annotator**:

| | v1.0 (desktop) | v1.1.0 (web) |
|---|---|---|
| Interface | OpenCV pop-up windows | Browser app: one server, any number of annotators |
| Models | SAM 2 | **SAM 2.1-L** or **SAM 3**, chosen per video |
| Propagation | 50 frames at a time | Whole video, forward and backward, in one press |
| Review | Replay every frame | Automatic **flags** (lost object, area or shape jump, stray piece, low score) grouped into issues |
| Corrections | Re-annotate | Add points on any frame and re-propagate; **undo** for everything |
| Saving | At the end | Every action is saved at once (SQLite); work resumes after a restart |
| Export | COCO JSON | COCO JSON with polygons, instance ids, hand sides and per-video info |

## Features

- **Click to segment.** Left-click adds a point on the object, right-click a point on what is not part of it. A new mask comes back in about 10 ms.
- **Track through the video.** `Enter` propagates every changed object forward to the end and backward to the previous prompt.
- **Review by exception.** Each frame gets checks: the mask vanished, its area or shape jumped, a detached piece appeared, or the model's score dropped. Flagged frames are grouped into issues that you **Fix**, **Dismiss** or accept.
- **Two models.** SAM 2.1-Large (fast) or SAM 3 (848M parameters), per video, with a one-click switch to compare them.
- **Batch work.** Point it at a folder of videos. The next videos' frames are extracted in the background, and **Next video** opens the next unfinished one.
- **Nothing gets lost.** Every click, rename and propagation is stored as it happens, and `Ctrl+Z` undoes any of them, including a whole propagation.
- **Annotators on other PCs.** One command serves the app over HTTPS with a password. The GPU work stays on the server.
- **COCO export.** Polygons, bounding boxes, instance ids that are stable across the video, and the exported frames.

<p align="center">
  <img src="assets/web/annotator.jpg" width="900" alt="The annotator after propagation: two objects, their masks on the frame, their tracks on the timeline, and three issues to review">
  <br><em>After one click per object and <code>Enter</code>: the masks, the per-object timeline, and the issues to review (right).</em>
</p>

## Requirements

| | |
|---|---|
| **GPU** | An NVIDIA GPU with CUDA. Developed and tested on an RTX 4090 (24 GB). A video of about 220 frames takes about 2.8 GB of GPU memory, and two videos are kept loaded (`ANNOT_MAX_SESSIONS`). The model weights add about 1 GB (SAM 2.1-L) and 3.4 GB (SAM 3). |
| **OS** | Windows 10/11 (tested). Linux should work the same way. macOS is not supported (no CUDA). |
| **Python** | 3.10 or newer (tested with 3.13) |
| **Git** | To clone the repository with its SAM 2 submodule |
| **Disk** | About 2 GB for the code and the SAM 2.1 weights (+3.5 GB for SAM 3). Each annotated video's frames are cached as JPEG (about 30–60 MB for 200 frames). |
| **Browser** | Chrome, Edge or Firefox |

`ffmpeg` is not needed: it comes with the `imageio-ffmpeg` package.

## Installation

### 1. Clone the repository with its submodule

```bash
git clone --recursive https://github.com/Deep-Vision-Lab/annotation-scheme.git
cd annotation-scheme
```

If you cloned without `--recursive`, run `git submodule update --init` to get `segmentanything/` (SAM 2).

### 2. Create a virtual environment

<table>
<tr><th>Windows (PowerShell)</th><th>Linux</th></tr>
<tr><td>

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

</td><td>

```bash
python3 -m venv .venv
source .venv/bin/activate
```

</td></tr>
</table>

### 3. Install PyTorch with CUDA, then the requirements

Pick the command for your CUDA version on [pytorch.org](https://pytorch.org/get-started/locally/). For CUDA 12.6:

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
```

Check that PyTorch sees the GPU:

```bash
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

It must print `True`.

### 4. Download the model weights

**SAM 2.1-Large** (required, 900 MB):

<table>
<tr><th>Windows (PowerShell)</th><th>Linux</th></tr>
<tr><td>

```powershell
Invoke-WebRequest https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_large.pt `
  -OutFile segmentanything\checkpoints\sam2.1_hiera_large.pt
```

</td><td>

```bash
wget -P segmentanything/checkpoints \
  https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_large.pt
```

</td></tr>
</table>

On Linux, `cd segmentanything/checkpoints && ./download_ckpts.sh` downloads all four SAM 2.1 sizes.

**SAM 3** (optional, 3.4 GB). The weights are gated on Hugging Face:
1. Open [huggingface.co/facebook/sam3](https://huggingface.co/facebook/sam3), sign in and request access (it is usually granted quickly).
2. Create an access token at [huggingface.co/settings/tokens](https://huggingface.co/settings/tokens), then:

```bash
hf auth login
hf download facebook/sam3 sam3.pt --local-dir checkpoints
```

This puts the weights at `checkpoints/sam3.pt`, where the annotator looks for them. Without them, everything works with SAM 2.1. A video set to SAM 3 then reports that the weights are missing.

## Run the annotator

```bash
python -m uvicorn webapp.server:app --host 127.0.0.1 --port 8000
```

Open **http://127.0.0.1:8000**. The first start loads SAM 2.1 in a few seconds. Stop the server with `Ctrl+C`; all work is already saved.

The video list starts with the folder `demo_data/`, which holds two short sample clips. To annotate your own videos, type a folder path on the home page and press **Use folder**. Videos (`.mp4 .mov .avi .mkv`) are found in the folder and in its direct subfolders, and each subfolder becomes a group.

<p align="center">
  <img src="assets/web/home.png" width="900" alt="Home page: video folder, model for new videos, videos grouped by subfolder">
</p>

### Letting other PCs connect

To let annotators on other PCs use the server's GPU, start it with:

```bash
python -m webapp.serve
```

- It serves **HTTPS on port 443** to the local network and prints the address to open, for example `https://192.168.1.20`. This PC can use `https://127.0.0.1`.
- The certificate is self-signed, so each browser warns once: click **Advanced → Continue**.
- Every other PC is asked for a password once (any user name works). A random password is printed at startup and saved in `webapp_data/https/password.txt`. Set `ANNOT_PASSWORD` to choose your own.
- Port 443 may need administrator rights on Linux. Set `ANNOT_HTTPS_PORT=8443` to use another port.
- Run only one server at a time: both commands use the same data and the same GPU.

## Annotating a video, step by step

1. **Open a video.** Press **Start annotating**, or **Open** on any video. The frames are extracted once (at 1024 px on the long side), and the video is loaded into the model.
2. **Pick the clip action** at the top left (for example *Cut*). Use **+ New action…** for an action that isn't listed.
3. **Add an object** with a key or the buttons on the left: `1` tool, `2` device, `3` left hand, `4` right hand, `5` component. For a tool, device or component, type its class name (the list is searchable; a new name is added).
4. **Click on the object.** Left-click on it, right-click on the background the mask has spilled into. Click a point again to remove it. Zoom with the mouse wheel and pan by dragging with the middle button to place points precisely.
5. **Propagate** with `Enter`. Every object with new points is tracked through the video. The timeline shows each object's track and the progress.
6. **Review the issues** in the right panel. **Go** jumps to an issue. **Fix** (`X`): add points there and press `Enter` again. **Dismiss** (`D`) a false alarm.

   <p align="center"><img src="assets/web/review.jpg" width="900" alt="Reviewing a flagged frame: the issue is highlighted on the timeline and in the issues list"></p>

7. **Accept** the frames: **Accept to here** (`A`), **Accept all clean** (everything except open issues), or **Accept all**.
8. **Finish video.** The export is written in the background and the next unfinished video opens. Finished videos are listed in the **Annotated** tab, where **Check ▸** opens one again for corrections.

   <p align="center"><img src="assets/web/annotated.png" width="900" alt="The Annotated tab with a finished video and three of its frames"></p>

Everything is saved as you go: closing the browser or restarting the server loses nothing.

## Keyboard shortcuts

Press `?` in the annotator for the full list.

| Key | Action | Key | Action |
|---|---|---|---|
| `1` `2` `3` `4` `5` | New tool / device / left hand / right hand / component | `Enter` | Propagate (both directions) |
| Left click | Include point | `Shift+Enter` | Propagate forward only |
| Right click / `Shift`+click | Exclude point | `Space` | Play / pause |
| `I` / `E` / `B` | Include point / exclude point / box tool | `←` `→` | Previous / next frame (`Shift`: 10 frames) |
| `[` `]` | Previous / next object | `F` / `Shift+F` | Next / previous issue |
| `Backspace` | Remove the last point | `X` / `D` | Fix / dismiss the current issue |
| `Esc` | Clear the points on this frame | `A` | Accept all frames up to here |
| `O` / `H` / `L` | Show masks / boxes / outlines | `Ctrl+Z` / `Ctrl+Y` | Undo / redo |
| Mouse wheel, middle drag, `0` | Zoom, pan, reset the view | `?` | Help |

## Output format

**Finish video** writes the video's annotation in COCO format to `webapp_data/export/`:

```
webapp_data/export/MAD-DetectionSegmentation/<subfolder>/<video name>/
    annotations.json
    images/<video>_00000.jpg      the annotated frames, 640 px wide
    vis/<video>_00000.jpg         the same frames with the masks drawn (only with "Save vis" ticked)
```

`annotations.json` has the standard `images`, `annotations` and `categories`, plus an `info` block:

```jsonc
{
  "images":      [{"id": 0, "file_name": "GX0190971_00000.jpg", "width": 640, "height": 560}, ...],
  "annotations": [{"id": 0, "image_id": 0, "category_id": 5, "instance_id": 1,
                   "bbox": [422.5, 276.25, 193.12, 283.75], "area": 19464.84, "iscrowd": 0,
                   "segmentation": [[[445.62, 282.5], [443.12, 285.62], ...]]}, ...],
  "categories":  [{"id": 0, "name": "screwdriver", "supercategory": "TOOL"}, ...],
  "info": {"model": "SAM2.1-L", "action": "Cut", "tool": "plier", "hands": 1, "fps": 29.97, "frames": 122,
           "objects": [{"instance_id": 1, "name": "plier", "supercategory": "TOOL", "annotated": true},
                       {"instance_id": 2, "name": "hands", "hand_side": "right", "annotated": true}], ...}
}
```

- `segmentation` holds polygons as lists of `[x, y]` points, in the exported frame's pixels.
- `instance_id` is the same object through the whole video. Hand annotations also carry `hand_side` (`left`/`right`).
- Category ids come from `webapp/mad_categories.json`. Ids never change, and a new class name gets the next free id.
- **Download JSON** in the annotator gives the current state of a video at any time, and `/api/v/<id>/export.json?fmt=rle` gives RLE masks instead of polygons.

## Segmentation models

The home page header has **Model for new videos**: SAM 2.1-L or SAM 3. A video keeps the model it was first opened with. To compare the two on the same video, use the model menu in the video's header: the clicks are kept and every object is marked *not propagated*, so `Enter` redoes the masks with the other model (`Ctrl+Z` brings the previous masks back).

<p align="center">
  <img src="assets/web/sam3.jpg" width="900" alt="The same interface with SAM 3: a vacuum cleaner tracked through the video">
</p>

| | SAM 2.1-Large | SAM 3 |
|---|---|---|
| Weights | 900 MB, downloaded from Meta | 3.4 GB, gated on Hugging Face |
| First load | about 1.5 s | about 6 s |
| Propagation (RTX 4090) | about 60–115 ms per frame | about 1.2–2× slower |

SAM 3's tracker is run per object, like SAM 2.1, so objects clicked on different frames are tracked independently (see `webapp/sam3model.py`). Both models can stay loaded at the same time.

## Configuration

Every setting has a default and is optional. To change one, copy `annot.env.example` to `annot.env` and uncomment the lines you need, or set environment variables (they take precedence). Restart the server after a change.

| Setting | Default | Meaning |
|---|---|---|
| `ANNOT_VIDEO_ROOT` | `demo_data` | First video folder shown. Any folder can be chosen on the home page. |
| `ANNOT_DATA_DIR` | `webapp_data` | Frames, the database and exports |
| `ANNOT_SEG_MODEL` | `sam2` | Model for new videos until the home page picks one (`sam2` or `sam3`) |
| `ANNOT_MODEL` | `l` | SAM 2.1 size: `t`, `s`, `b` or `l` (download the matching checkpoint) |
| `ANNOT_SAM3_CHECKPOINT` | `checkpoints/sam3.pt` | SAM 3 weights |
| `ANNOT_BF16` | `1` | bf16 + TF32. Set `0` on GPUs older than RTX 30xx / A100. |
| `ANNOT_MAX_SESSIONS` | `2` | Videos kept loaded on the GPU. Lower it if the GPU runs out of memory. |
| `ANNOT_EXPORT_WIDTH` | `640` | Width of exported frames |
| `ANNOT_HTTPS_PORT`, `ANNOT_PASSWORD` | `443`, random | For `python -m webapp.serve` |

The review flag thresholds are in `webapp/config.py` (`FLAGS`). The complete list of settings, and how every feature works, is in the [reference guide](webapp/README.md).

<details>
<summary><b>Optional lab integrations</b> (off unless configured)</summary>

These were built for the MAD dataset project and stay hidden unless their settings are given:

- **Metadata DB** (`ANNOT_MAD_ROOT`): a SQLite DB listing each video's action and objects. Objects are then pre-filled, and already annotated videos are hidden.
- **Publish to a cluster** (`ANNOT_PUBLISH_REMOTE`, needs [rclone](https://rclone.org/)): copies finished exports to a remote folder and registers them in the metadata DB, with backups and checks.
- **Google Drive folders and workflow segments** (`ANNOT_SHEET`, `ANNOT_SEGMENT_DEST`, needs rclone): paste a Drive folder link as the video folder. Long workflow videos are cut into action segments listed in a Google Sheet, and finished segments are uploaded back to Drive.

See the [reference guide](webapp/README.md) for details.
</details>

## Troubleshooting

| Problem | Fix |
|---|---|
| `torch.cuda.is_available()` prints `False` | Install the CUDA build of PyTorch (step 3) and an up-to-date NVIDIA driver. |
| `CUDA out of memory` | Set `ANNOT_MAX_SESSIONS=1`, use a smaller SAM 2.1 (`ANNOT_MODEL=b`), or avoid keeping both models loaded. |
| SAM 2.1 fails to load / `No module named 'sam2'` | The submodule is missing: `git submodule update --init`. Check that `segmentanything/checkpoints/sam2.1_hiera_large.pt` exists. |
| "SAM 3 failed to load: weights not found" | Download `sam3.pt` (step 4), or point `ANNOT_SAM3_CHECKPOINT` at it. No restart is needed. |
| A warning about "Skipping the post-processing step" when SAM 2 loads | Harmless: SAM 2's optional CUDA extension isn't built. Results are the same. |
| Other PCs can't connect | Use `python -m webapp.serve`, open `https://` (not `http://`), and allow the port in the firewall. |
| Port 8000 or 443 is in use | Another server is running. Stop it, or choose another port (`--port 8001`, `ANNOT_HTTPS_PORT`). |

## Project structure

```
annotation-scheme/
├── webapp/                 the web annotator
│   ├── server.py           HTTP API (FastAPI)
│   ├── serve.py            HTTPS + password for other PCs
│   ├── engine.py           model sessions, frame extraction, propagation, flags, COCO export
│   ├── sam3model.py        SAM 3 tracker driven per object
│   ├── config.py           settings (ANNOT_* / annot.env)
│   ├── static/             the browser app (HTML, CSS, JavaScript)
│   └── README.md           reference guide
├── segmentanything/        SAM 2 (git submodule: facebookresearch/sam2)
├── sam3src/                SAM 3's `sam3` package (facebookresearch/sam3, SAM License)
├── checkpoints/            put sam3.pt here (not in git)
├── demo_data/sample/       two short sample clips
├── tests/                  unit tests (python -m tests.test_config, ...)
├── annot.env.example       all settings, commented
└── requirements.txt
```

## Previous version (v1.0)

The desktop tool (OpenCV windows, `AnnotationScheme/annotation_scheme.py`) is kept on the [`v1.0` branch](https://github.com/Deep-Vision-Lab/annotation-scheme/tree/v1.0) and in the [`v1.0.0`](https://github.com/Deep-Vision-Lab/annotation-scheme/releases/tag/v1.0.0) / `v1.0.1` tags:

```bash
git clone --recursive --branch v1.0 https://github.com/Deep-Vision-Lab/annotation-scheme.git annotation-scheme-v1
```

## Citation

If you use this tool, please cite it (see also [`CITATION.cff`](CITATION.cff)):

```bibtex
@software{mad_annotation_scheme,
  title   = {MAD: Semi-Automated Video Annotation Pipeline},
  author  = {Naamneh, Said and Atamni, Nour and Madi, Boraq and Amar, Islam and Abdallah, Loai and El-Sana, Jihad},
  version = {1.1.0},
  doi     = {10.5281/zenodo.25305891},
  url     = {https://github.com/Deep-Vision-Lab/annotation-scheme}
}
```

## Acknowledgements

This tool builds on [SAM 2](https://github.com/facebookresearch/sam2) (Apache 2.0) and [SAM 3](https://github.com/facebookresearch/sam3) (SAM License, see `sam3src/LICENSE`) by Meta AI.
