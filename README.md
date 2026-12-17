# football-vision

**When a football player is partly hidden or briefly undetected, what helps
a tracker keep the same ID on the same person — and where does it still
fail?**

This repository is a small, reproducible investigation of that question on
wide-angle match footage. It combines a pretrained person detector
(YOLO11n) with the ByteTrack and BoT-SORT trackers from Ultralytics, runs
them on identical decoded frames, and checks selected overlap events by hand.
No model was trained.

## Key findings

* **Weak detections reduce fragmentation.** Lowering the detector cutoff
  from 0.25 to 0.10 let ByteTrack use the low-score boxes that partly hidden
  players still produce. On a 25-second clip, IDs seen in fewer than three
  frames fell from **18 to 11**, and the longest same-ID span grew from
  **230 to 625 frames** (the whole clip).
* **Longer tracks do not guarantee the correct player.** In event E3, the
  BoT-SORT run with appearance features (run D) moved **ID 116 from a blue
  player to a white player** 0.3 s after the two players overlapped; the
  blue player then received a new ID, 448. This was confirmed by the
  author frame by frame in the video. Run D still has a 625-frame track
  elsewhere — track length says nothing about whether an ID stayed on the
  right person.
* **A controlled test separates the two failure types.** With synthetic
  boxes, the 0.10 cutoff kept one ID through eight weak detections, but
  when the detector returns nothing, neither cutoff can keep the ID.

![Synthetic ByteTrack timeline: only weak detections passed to the tracker keep the ID](docs/continuity.png)

*Synthetic evidence: generated boxes fed to the installed ByteTrack, not match footage.*

## Experiment: four tracker configurations on the same frames

One 25-second window (97–122 s, 625 frames at 25 fps, 3840×1906) of a
static wide-angle recording, chosen **before any tracker ran** from
detector-only overlap statistics. Every run uses the same frames, weights,
`imgsz=1280` and a fresh tracker; only the tracker and detector cutoff change.

| Run | Tracker | Detector cutoff | Unique IDs | IDs seen < 3 frames | Longest same-ID span (frames) | Boxes scored < 0.25 | Frame loop (CPU) |
|---|---|---:|---:|---:|---:|---:|---:|
| A | ByteTrack (app default) | 0.25 | 135 | **18** | 230 | 0 | 28.2 s |
| B | ByteTrack | 0.10 | 131 | **11** | 625 | 1087 (14 %) | 26.8 s |
| C | BoT-SORT, ReID off | 0.10 | 109 | 7 | 625 | 1213 (15 %) | 46.1 s |
| D | BoT-SORT, ReID on (YOLO detector features) | 0.10 | 164 | 28 | 625 | 1966 (21 %) | 46.9 s |

All four runs were aligned frame by frame, and a second independent
execution produced identical track tables. Unique IDs are **not** a player
count. These numbers describe fragmentation only; they cannot tell whether
an ID stayed with the correct player. In run D, Ultralytics' `model: auto`
pools YOLO's own feature maps per box — it is not a dedicated person
re-identification network.

**Identity review.** Four overlap events (E1–E4) were fixed from detector
geometry before tracking. For each event and run there is a review row and
a five-panel contact sheet. So far **one of the 16 rows is human-verified**:
E3 / run D, outcome `id_transferred_to_other`. The other 15 are pending, so
no tracker ranking by identity is claimed, and no IDF1, HOTA or ID-switch
numbers are reported (there is no ground truth for this clip).

Full method, the E3 timeline, possible causes and limitations:
**[docs/experiment.md](docs/experiment.md)**.

## Architecture

```
video ──► video_io (decode) ──► YOLO11n person detection ──► tracker (ByteTrack / BoT-SORT)
                                        │                               │
                                        ▼                               ▼
                       events.py: detector-only scan        pipeline.py → tracks.csv, frames.csv,
                       → overlap events E1–E4               metadata.json (settings, diagnostics, timing)
                                        │                               │
                                        └──────────► comparison.py ◄────┘
                                                     paired A/B/C/D summaries
                                                            │
                                                            ▼
                                       review.py: review sheet, contact sheets,
                                       side-by-side video → human review → summary
```

| Path | Role |
|---|---|
| `compare_tracking.py` | CLI for the experiment: synthetic demo, scan, comparison, review export, review summary |
| `video_app.py` | Streamlit app (Croatian UI): process a local or uploaded video, export annotated video and CSV, exclude a referee, plot a trajectory |
| `src/video_analysis/tracking.py` | YOLO + tracker wrapper with a fresh tracker per run and runtime diagnostics (incl. ReID feature check) |
| `src/video_analysis/pipeline.py`, `export.py` | Frame loop, `tracks.csv` / `frames.csv` / `metadata.json` |
| `src/video_analysis/events.py` | Tracker-independent event selection from detector boxes |
| `src/video_analysis/comparison.py` | Run specs A–D, validity and alignment checks, paired summaries |
| `src/video_analysis/review.py` | Review sheet, contact sheets, side-by-side video, review summary |
| `src/video_analysis/synthetic_demo.py` | Weight-free ByteTrack test |
| `configs/trackers/botsort_reid.yaml` | BoT-SORT configuration with ReID enabled |
| `tests/` | Offline tests: no weights, no network, no private video |

## Installation (Windows PowerShell)

```powershell
git clone https://github.com/lcoric3/football-vision.git
cd football-vision
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python -m pytest -q
```

Tested with Python 3.13.7, Ultralytics 8.4.159 and PyTorch 2.14 (CPU) on
Windows 11. For the real-video commands, place `yolo11n.pt`
([Ultralytics YOLO11](https://docs.ultralytics.com/models/yolo11/)) in
`data/models/` or pass `--weights <path>`. The Streamlit app can download
the weights on its first run. The synthetic demo needs no weights.
Linux/macOS setup and GPU notes: [docs/video_analysis.md](docs/video_analysis.md) (Croatian).

## Usage

```powershell
# 1. Weight-free synthetic test; prints the ID per frame and redraws docs/continuity.png
python compare_tracking.py --demo

# 2. Choose an interval and events from detector geometry only (no tracker)
python compare_tracking.py --scan --video "data/videos/match.mp4" --seconds 25

# 3. Run A–D on that interval
python compare_tracking.py --video "data/videos/match.mp4" --start 97 --seconds 25 --suite portfolio

# 4. Re-export review images or a side-by-side video from saved results (no YOLO, no tracker)
python compare_tracking.py --from-comparison "data/video_runs/comparisons/<run>" --video "data/videos/match.mp4"
python compare_tracking.py --from-comparison "data/video_runs/comparisons/<run>" --video "data/videos/match.mp4" --no-review --export-demo D

# 5. Summarise the review sheet after filling it in by hand
python compare_tracking.py --summarize-review "data/video_runs/comparisons/<run>/review/aligned/review_sheet.csv"
```

Outputs go to `data/video_runs/comparisons/<timestamp>_<video>_<start>s_<len>s/`
(`comparison.json`, `interpretation.md`, `run_A…D/`, `review/`). Runs that
fail, skip frames or are misaligned are excluded from paired comparisons
with the reason recorded. Re-exports never overwrite an earlier review sheet.
The review procedure is in [docs/experiment.md](docs/experiment.md#manual-review).

**Streamlit app**

```powershell
streamlit run video_app.py   # from the project root
```

For large files on the same machine, use **Lokalna putanja** (local path).
Upload accepts files up to 1024 MB (`.streamlit/config.toml`). A 250 MB
upload sent directly to the local server was accepted; uploads of that size
through a browser have not been tested.

## Limitations

* One clip, one 25-second window, four events, one static camera; tracked
  person boxes are small (median about 62 px tall, middle half 50–89 px).
* Only one identity outcome is human-verified. Fragmentation counts are not
  identity accuracy.
* Events come from detector geometry: fully hidden players, single merged
  boxes, true crossings and players leaving the frame are under-represented
  or missed. Details in [docs/experiment.md § 5a](docs/experiment.md#5a-automatic-crossing--occlusion-detection).
* The cause of the E3 switch (motion prediction, weak appearance features,
  or a merged low-score box) is not established; association costs were
  not logged.
* Timing is from one 12-core CPU and includes video decoding.

## Next step

Test whether appearance embeddings can separate a player from a nearby
player at this resolution: compare tracklets of the **same** player before
and after an occlusion against a **neighbouring** player, using the YOLO
detector features from run D and a dedicated person re-identification model.
E3 is the first test case.

## Data and privacy

Match footage, frames, crops, derived videos, model weights and all
experiment outputs under `data/` are excluded from Git. Only the synthetic
figure `docs/continuity.png` is published.

## AI-assisted development

An AI coding assistant (Claude Code) was used for code review,
implementation, tests and drafting documentation. A preliminary
AI-assisted reading of the review images is kept separately and is not
reported here as a result. The author ran the experiments locally, checked
the outputs and personally verified the E3 / run D identity failure.

## Credits

* Detection: [Ultralytics YOLO11](https://docs.ultralytics.com/models/yolo11/)
  pretrained on COCO (`yolo11n.pt`), AGPL-3.0 / Ultralytics licence.
* Tracking: Ultralytics implementations of ByteTrack (Zhang et al.,
  *ByteTrack: Multi-Object Tracking by Associating Every Detection Box*,
  ECCV 2022) and BoT-SORT (Aharon et al., *BoT-SORT: Robust Associations
  Multi-Pedestrian Tracking*, 2022).
* Video I/O: OpenCV, FFmpeg via `imageio-ffmpeg`; UI: Streamlit.
