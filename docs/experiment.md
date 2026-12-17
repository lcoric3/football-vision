# Experiment: keeping a player's track ID through occlusion

**Question.** When a football player is partly hidden or briefly undetected,
what helps the tracker keep the same ID on the same person — and where does
it still fail?

This is a small, reproducible student investigation built on top of
pretrained components: the person detector is Ultralytics' pretrained
YOLO11n (COCO) and the trackers are the ByteTrack and BoT-SORT
implementations that ship with Ultralytics 8.4.159. No model was trained.
What this repository adds is the controlled comparison, the event-selection
and review procedure, and the bookkeeping that makes the runs comparable.

## 1. Synthetic test (public evidence)

`python compare_tracking.py --demo` feeds generated boxes straight into the
installed `BYTETracker` — no YOLO weights, no video, no network. One 20×40 px
"player" stands still for 5 frames and then moves 2 px per frame for 18
frames. During frames 6–13 the detector either

* still sees the player, but with a **weak score of 0.18** (as under partial
  occlusion), or
* **misses the player completely** (full occlusion / player outside the frame).

A detector cutoff of 0.25 (app default) or 0.10 is applied *before* tracking,
like YOLO's `conf` argument. The tracker is stepped on every frame, including
empty ones, and each of the four runs starts with fresh state.

![Synthetic ByteTrack timeline](continuity.png)

| Gap type | Cutoff 0.25 | Cutoff 0.10 |
|---|---|---|
| weak boxes (score 0.18) | ID 1 → **new ID 2** after the gap | **ID 1 kept**, reported in 8/8 gap frames |
| no boxes at all | ID 1 → new ID 2 | ID 1 → new ID 2 |

In this sequence, a cutoff of 0.25 filters out every weak box before
ByteTrack can use its second association step. With a cutoff of 0.10,
the 0.18 boxes reach the tracker. If the detector returns nothing,
lowering the threshold alone cannot restore the missing observations.
The first returning box in frame 14 does not yet have a confirmed ID
in the runs that lost the track. Those runs report a new ID in frame 15.

## 2. Real clip: paired comparison

**Clip.** A single 4-minute wide-angle recording of a match (3840×1906,
25 fps, static elevated camera, small players). The footage, frames and
derived videos stay private.

**Choosing the interval and events without looking at tracker output.**
`--scan` runs the detector alone (`model.predict`, no tracker) on 5 frames
per second of the whole video and finds short (≤ 6 s) overlaps between two
person boxes (overlap ≥ 25 % of the smaller box; probable double detections
of one person are skipped). The 25-second window with the most such overlaps
was 97–122 s (7 overlaps; ties broken by total overlap time). Four events in
that window were fixed **before any tracker ran** (all are partial-occlusion
candidates; the detector-only heuristic found no clear left/right crossing in
this clip, and exit-and-return events are not detected automatically — see
[5a](#5a-automatic-crossing--occlusion-detection) for why).

**Runs.** Same 625 decoded frames, same weights (SHA-256 recorded),
`imgsz=1280`, class *person*, CPU, no ROI; fresh tracker per run, persistent
state within a run, separate output directories. Only the tracker YAML and
the detector cutoff change.

| Run | Tracker | Detector conf | Purpose |
|---|---|---:|---|
| A | ByteTrack | 0.25 | Existing baseline (app default) |
| B | ByteTrack | 0.10 | Do weak detections help? |
| C | BoT-SORT, ReID off | 0.10 | Different tracker, same detector threshold |
| D | BoT-SORT, ReID on (`model: auto`) | 0.10 | Effect of appearance features |

For D the runtime check confirmed that at least one tracked object carried appearance
features in each of the 625 frames. This check alone does not establish
which matches used appearance. Note that `model: auto` does **not** load a person
re-identification network: Ultralytics pools the YOLO detector's own feature
maps for each box. D therefore tests "detector features as appearance", not
a dedicated ReID model.

**Track length and count summary** (same filtering in every run: rows with an ID,
no manual corrections). All four runs completed, were aligned frame by
frame, and a second independent execution produced byte-identical track
tables.

| Run | Unique IDs | IDs seen < 3 frames | Longest same-ID span (frames) | Median frames per ID | Confirmed boxes with score < 0.25 | IDs per frame | Frame loop (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| A | 135 | 18 | 230 | 13 | 0 | 10.3 | 28.2 |
| B | 131 | 11 | 625 (whole clip) | 21 | 1087 (14 %) | 12.1 | 26.8 |
| C | 109 | 7 | 625 | 29 | 1213 (15 %) | 12.6 | 46.1 |
| D | 164 | 28 | 625 | 12 | 1966 (21 %) | 15.0 | 46.9 |

*Frame loop* = video decoding + YOLO + tracker + CSV rows on a 12-core CPU,
without rendering; model loading excluded. Unique IDs are **not** a player
count: one player can receive many IDs.

**Paired reading.**

* **A vs B** (only the detector cutoff changes): ByteTrack really used the
  weak detections — 14 % of its confirmed boxes in B had scores below 0.25.
  At least one ID survived the whole 25 s (A's longest was 9.2 s), short
  fragments dropped from 18 to 11, and about two more people per frame
  carried an ID. This matches the synthetic test.
* **B vs C** (tracker changes). BoT-SORT without ReID returned the fewest
  distinct IDs (109) and short IDs (7). Its frame loop took 46.1 seconds,
  compared with 26.8 seconds for B.
* **C vs D** (appearance features enabled). D produced more short IDs
  (28 vs 7) and more IDs per frame (15.0 vs 12.6). These counts could reflect
  different coverage, false positives or fragmentation. They do not
  establish why D differed, or whether the extra IDs were wrong.

These are track-level summaries. A long track can switch people, and
different numbers of tracked observations affect the opportunity to
create short tracks. The same-player check below is a separate step.

## 3. Identity on the same events

For each event and run, `review/review_sheet.csv` lists the ID on the
target's detector box when the overlap starts, the IDs on the two boxes when
it ends, whether the target's ID is still in the picture 0.8 s later, and a
purely mechanical `auto_hint`. Contact sheets show five times for each run. **T** appears only on the
entry frame, where the detector box was measured. The earlier frame
provides context. All timestamps use seconds from the source video.

| Event | Overlap (source time) | Mechanical hint, runs A / B / C / D |
|---|---|---|
| E1 | 103.4–104.2 s | target's ID absent 0.8 s later in all four runs |
| E2 | 107.6–108.0 s | A: no ID on the target; B, D: ID absent later; C: ID elsewhere |
| E3 | 114.0–114.4 s | A, B, C: ID absent later; D: ID now on the neighbour's box |
| E4 | 118.2–119.8 s | A, D: ID elsewhere; B: ID on the neighbour's box; C: no ID on the target |

The hints are tracker output, not identity verdicts: "ID absent later" can
mean the same player received a new ID, or that the player left the crop;
"ID on the neighbour's box" can be a transfer or a mistake of the geometric
heuristic.

### 3a. Human-verified result: E3, run D (1 of 16 rows)

The author watched the A vs D side-by-side video frame by frame
(`--export-demo D`, private) and recorded this in
`review/aligned/review_sheet.csv`:

| Source time | Human observation (run D, BoT-SORT + detector-feature ReID) |
|---|---|
| 114.00 s | ID 116 is on the blue player (overlap entry) |
| 114.40 s | the two players overlap |
| 114.72 s | ID 116 moves to the white player |
| 115.12 s | the blue player receives a new ID, 448 |
| 115.20 s | the wrong assignment is confirmed |

Outcome: **`id_transferred_to_other`**. The tracker output agrees with
this timeline: IDs 116 and 345 are reported alternately in frames
2856–2866, with overlapping boxes in six of those frames; 345 ends at
frame 2866 (114.64 s); 116 reappears at frame 2868 (114.72 s) where 345 was
last seen and reverses its horizontal direction; 448 starts at frame 2878
(115.12 s). The switch happens 0.32 s *after* the detector-measured overlap
ended and *between* the "exit" and "after" panels, so the five stills alone
could not show it — the video in motion was needed.

What this example shows, and what it does not:

* **Observed.** Run D keeps at least one ID for the whole 25 s and has
  appearance features enabled, yet in this event it handed ID 116 to a
  player in a different kit colour. Track-length summaries therefore do not
  show whether an identity is correct.
* **Not established.** *Why* the association chose the white player. Plausible
  causes, none tested: (1) a Kalman motion prediction that, after a short
  occlusion, fitted the white player's box better; (2) detector feature
  maps pooled from small, overlapping boxes (median box about 62 px tall)
  that carry little kit-colour information and mix both players; (3) the
  low detector cutoff (0.10) admitting a box that covered both players
  during the overlap. Distinguishing them would need the per-frame
  association costs, which were not logged.
* It is one row of one run. It says nothing about how often A, B or C
  make the same mistake; those rows are still pending.

### 3b. Preliminary AI-assisted assessment (not human-verified)

A *preliminary AI-assisted* visual assessment of the five-panel contact
sheets covers all 16 rows (`review/aligned/review_sheet_ai.csv`, kept
separate from the human sheet). It is not ground truth and is reported only
to show where the difficulty lies:

| Event | A: ByteTrack 0.25 | B: ByteTrack 0.10 | C: BoT-SORT | D: BoT-SORT + ReID |
|---|---|---|---|---|
| E1 | uncertain | uncertain | no usable track | uncertain |
| E2 | no usable track | uncertain | ID transferred | uncertain |
| E3 | same player, new ID | same player, new ID | same player, new ID | ID transferred |
| E4 | uncertain | uncertain | no usable track | uncertain |
| **Kept ID** (AI-assisted) | **0/4** | **0/4** | **0/4** | **0/4** |

Half of the rows (8/16) are *uncertain*. In four of them the assessment
notes that at overlap entry a single tracked box already covers both
players, and in two more that two tracked boxes overlap at entry, so it is
unclear which person the entry ID belongs to. In this
preliminary assessment, the lower fragmentation of runs B and C did not
show up as kept identities on these four events. With four events and no
human verification this is an observation, not a ranking of the trackers.
No IDF1, HOTA or ID-switch numbers are claimed — there is no ground truth
for this clip.

The human check of E3 / D (section 3a) agrees with the AI-assisted
"ID transferred" label for that row; the other 15 AI labels remain
unchecked. The human summary is generated separately
(`review/aligned/review_summary_human.json`: run D 1 reviewed, 3 pending;
runs A–C 0 reviewed) and is never merged with the AI-assisted files.

<a id="manual-review"></a>
**How to review.** Use the same source video. To regenerate images from
an earlier comparison without rerunning the detector or trackers, substitute
your comparison directory and original MP4 in this command.

```powershell
python compare_tracking.py --from-comparison "data/video_runs/comparisons/<run>" --video "data/videos/match.mp4"
```

A re-export creates a fresh sheet in `review/aligned/` (or `aligned_2/`,
etc.) with all decisions pending. Earlier images, notes and verdicts are
preserved in their original directories. Use the directory printed by the
command. A new comparison writes directly into its own `review/` folder.

Read one row of images at a time. Follow the person marked **T** at
entry through the overlap and check the same person after it. The outer
panels give 0.8 seconds of context on either side. The legacy CSV names
`target_id_before` and `id_at_target_pos_after` refer to **entry** and
**exit** respectively. The two overlap timestamps identify those frames.
Consult the source video in motion if a still is ambiguous.

In the matching CSV row set `review_status` to `reviewed` and select
`same_player_kept_id`, `same_player_new_id`, `id_transferred_to_other`,
`no_usable_track` or `uncertain`. If it is unclear which person emerged,
use `uncertain`. Leave unseen rows pending. Save the CSV and run
`python compare_tracking.py --summarize-review "<path>/review_sheet.csv"`.
Only reviewed rows count. The like-for-like summary uses events reviewed
in every run represented in the sheet.

## 4. What this shows so far

* At a cutoff of 0.10 ByteTrack could use weak boxes, and the number
  of short IDs fell from 18 to 11 on this clip.
* BoT-SORT without ReID returned the fewest short IDs in the four runs.
* One human-verified failure: in E3, run D transferred ID 116 from the
  blue player to the white player, although D keeps at least one ID for
  the whole clip. Longer tracks do not guarantee the correct identity.
* The other 15 identity rows are not human-verified. A preliminary
  AI-assisted assessment found the ID kept in 0 of 4 events for every run,
  with 8 of 16 rows uncertain.
  The app keeps ByteTrack at 0.25 as its default.

## 5. Limitations

### 5a. Automatic crossing / occlusion detection

The event scan is deliberately tracker-independent, which avoids choosing
events after seeing which tracker failed. That choice has costs:

* **It only sees what the detector sees.** An event needs *two* person
  boxes at cutoff 0.25 overlapping by ≥ 25 % of the smaller box. When one
  player is fully hidden, or YOLO returns a single box for both players,
  there is no pair and no event. The hardest occlusions are therefore the
  ones least likely to be selected.
* **Crossings are structurally under-detected.** Within an episode the two
  boxes are carried from sample to sample by nearest horizontal centre,
  with no velocity. When two players actually pass each other, the
  assignment with the smaller displacement is usually the "bounce" (each
  box stays on its side), so `order_swapped` rarely fires. That is a likely
  reason why no crossing candidate was found in this clip — not evidence
  that no crossings occurred.
* **5 fps sampling.** Overlap start and end are quantised to 0.2 s, and
  overlaps shorter than one sample can be missed. In E3 the ID switch came
  0.32 s after the measured overlap end.
* **The duplicate filter can remove real events.** Pairs with nearly the
  same horizontal centre (< 20 % of the mean width) or very different heights
  (ratio > 1.6) are treated as one person detected twice. A genuine near-total
  occlusion, or a player much closer to the camera, can be dropped.
* **Exit-and-return and fully missed players are not detected at all;**
  the scan never links observations across a gap with no boxes.
* **No team or kit information.** The scan cannot tell a teammate
  overlap (similar appearance, hardest for ReID) from an opponent overlap
  (different kits, as in E3).
* **Window choice favours crowded play.** Picking the 25 s with the most
  overlaps gives many events per minute of review, but not a representative
  sample of the match.

### 5b. Measurement and review

* One clip, one 25-second window, four automatically chosen events, one
  camera setup; small players (median tracked box about 62 px tall, middle
  half 50–89 px) and a static wide view.
* The summaries describe track lengths and counts. We lack identity labels.
* The entry ID is the tracked box with IoU ≥ 0.5 to the target's detector
  box. A tracked box that covers *both* players can pass this test, so the
  entry ID itself can be ambiguous.
* Five stills per run can miss a switch that happens between panels
  (E3 / run D); the source video in motion is the reference.
* Only one of 16 identity rows is human-verified, by one reviewer; there is
  no second reviewer to measure agreement. The other outcomes come from a
  preliminary AI-assisted pass.
* Per-frame association costs (motion vs appearance) were not logged, so
  the cause of a switch cannot be read from the outputs.
* Timing is from one CPU machine and includes video decoding.

## 6. Next experiment (future work, not implemented)

Measure whether appearance embeddings can tell a player from a nearby
teammate at this resolution: for each reviewed event, take two short
tracklets of the **same** player (before and after the occlusion) and one of
the **nearest teammate**, crop the boxes, embed them with (a) the YOLO
detector features used in run D and (b) a dedicated person re-identification
model, and compare cosine similarity *same player* vs *teammate*. Estimate how often the same-player pair scores higher.
E3 / run D is the natural first case: the blue player before 114.0 s, the
blue player after 115.12 s (ID 448) and the white player who took ID 116.
Also examine ambiguous pairs where motion or position may be useful.

## 7. Reproduce

```powershell
python compare_tracking.py --demo
python compare_tracking.py --scan --video "data/videos/match.mp4" --seconds 25
python compare_tracking.py --video "data/videos/match.mp4" --start 97 --seconds 25 --suite portfolio
```

Outputs: `data/video_runs/comparisons/<timestamp>_<video>_<start>s_<len>s/`
with `comparison.json`, `interpretation.md`, `run_A…D/` (`tracks.csv`,
`frames.csv`, `metadata.json` with effective tracker settings and runtime
diagnostics) and `review/` (events, review sheet, contact sheets). All of it
is ignored by Git.
