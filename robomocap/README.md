# RoboMoCap dataset processing

Code that turns the vendor files shipped in the release (`raw/`, `videos/`, `calibration/`) into the released
motions, cameras and sensors. Input is a downloaded copy of the Hugging Face release; output is a rebuilt release with
the same layout.

```
robomocap/
  io/        release-layout session adapter; readers for Nokov CSV/TRC, device sqlite, video, headset calibration
  qc/        per-session blocker check (sanity), SMPL-X fit render
  sync/      one time base for all streams (head gyro vs Tracker0 alignment, camera frame times)
  calib/     rig-to-Tracker0 transform (provider calibration, gyro gate, video solve), canonical Z-up frame
  fit/       marker check, marker swap relabelling, SMPL-X fit (body shape per participant, wrist correction)
  hands/     optional: GSI import, finger registration onto SMPL-X                          (hands/README.md)
  objects/   optional: vision object tracking (WAPR)                                         (objects/README.md)
  scene/     optional: static scene reconstruction (MapAnything)                             (scene/README.md)
  export/    markers/skeleton, mocap object poses, release layout writer
  scripts/   preprocess_session (all stages of one session), build_release
  data/      per-session and per-participant tables the stages read (see below)
```

## Setup

```bash
conda env create -f environment.processing.yml && conda activate robomocap
export ROBOMOCAP_DATA=/path/to/robocap-body       # downloaded release (input)
export ROBOMOCAP_WORK=/path/to/work               # intermediate files, one folder per session
export ROBOMOCAP_OUT=/path/to/rebuilt-release     # output of build_release
export ROBOMOCAP_MODELS=/path/to/body_models      # smplx/SMPLX_{NEUTRAL,MALE,FEMALE}.npz
```

Commands run from the repository root. SMPL-X model files are not redistributable: register at
https://smpl-x.is.tue.mpg.de and place `SMPLX_*.npz` in `$ROBOMOCAP_MODELS/smplx/`.

Download only what the pipeline reads (per session: `raw/`, `videos/`; plus `metadata/`, `calibration/`, `objects/`):

```bash
hf download BitRobot/robocap-body --repo-type dataset --local-dir $ROBOMOCAP_DATA \
    --include "metadata/*" "calibration/*" "objects/*" \
              "actions/locomotion_primitives/P01/session_013/raw/*" "actions/locomotion_primitives/P01/session_013/videos/*"
```

## Running

```bash
python -m robomocap.scripts.preprocess_session actions/locomotion_primitives/P01/session_013
python -m robomocap.scripts.build_release 'actions/locomotion_primitives/P01/*'
```

Sessions are addressed by release path or by the original `<date>/<primitive>/<session>` name
(`metadata/session_map.csv`); patterns accept wildcards. Every stage is also a module of its own
(`python -m robomocap.sync.run <patterns> --jobs 8`, ...), which is how to process many sessions in parallel.

| Stage | Module | Writes in `<work>/<session>/` |
|---|---|---|
| sanity | `qc.sanity` | `logs/sanity.json` |
| sync | `sync.run` | `meta.json`, `mocap.npz`, `tracker0.npz`, `imu_*.npz`, `mag_*.npz`, `video_<cam>.npz`, `mocap_body1.npz` |
| rig | `calib.rig` | `rig_tracker.json`, `meta.json['rig_tracker']` |
| canon | `calib.canonical run` | `mocap_zup.npz`, `tracker0_zup.npz`, `rig_zup.npz`, `cameras_zup.npz`, `meta.json['canonical']` |
| gsi | `hands.gsi` | `gsi_hand/` (delivery import, or `--stages from-release`) |
| smplx | `fit.smplx run` | `smplx.npz`, `meta.json['smplx']` |
| relabel | `fit.relabel` | corrected `mocap.npz` / `mocap_zup.npz` (originals kept), then refit |
| body1 | `fit.smplx body1` | `smplx_body1.npz` (HH takes) |
| hands | `hands.register` | fingers in `smplx.npz`, `meta.json['hands_registration']` |
| objects | `export.objects run` | `objects.npz`, `object_markers.npz`, `objects.json` |
| export | `export.mocap` | `markers.npz`, `skeleton.npz` |

Run times on one CPU core per session (2-min take): sync ~20 s, rig ~1 s (video solve ~6 min, ~22% of sessions),
canonical ~3 s. The SMPL-X fit is the long stage; use a GPU (`--device cuda`).

## Tables in `robomocap/data`

| File | Content |
|---|---|
| `capture_blocks.json` | floor plane per Nokov capture block, fitted from foot contacts pooled over every take of the block |
| `participant_shapes.json` | SMPL-X betas per participant (median over that participant's sessions) |
| `participant_overrides.json` | sessions recorded under the wrong participant name |
| `body1_pairs.json` | second person of HH takes per capture date |

The first two are dataset-level fits. `python -m robomocap.calib.canonical planes` and
`python -m robomocap.fit.smplx shapes` refit them from the sessions in `--work` and write
`<work>/capture_blocks.json` and `<work>/_shapes/participants.json`, which then take precedence.

## Differences from the original pipeline

The method is the same as the one that produced the release; the code was restructured for a release-layout input.
Verified on downloaded sessions: sync (clock offset, all frame timestamps, IMU) and rig calibration (provider and
video solve) reproduce the release exactly, camera poses to float32 rounding (<= 2.4e-7); markers, skeleton, mocap
object poses and registered GSI fingers match bit for bit. A full-length SMPL-X refit was not compared (GPU stage). Known differences:

**Input**
- Input is the release (`raw/`, `videos/`, `calibration/`, `metadata/`), not the vendor upload. Files carry the
  release names; the vendor manifest is `raw/manifest.json`. Videos are read in place, not copied.
- Participant comes from the manifest and `participant_overrides.json`; the fallback to the participant name in the
  mocap file name is gone (file names are normalised in the release).
- `participant_overrides.json` is applied, the release was not refitted with it: the ten 20260909 sessions it moves
  from mahui to daihaoxiang are fitted with daihaoxiang's male shape here, while the released fits use mahui's female
  shape. Delete those entries to reproduce the release. The eleventh entry only normalises a misspelt name.
- The two sessions with an unset device clock (1970) carry a placeholder date (20261028) in the release; that is
  what the pipeline sees.

**Dataset-level fits**
- Floor planes and participant shapes ship as tables (above) instead of being refitted from the whole dataset on
  every run. A session whose capture block is not in the table takes a block of the same date, else no levelling.
- A participant missing from the shape table gets a shape pass on that session alone.
- The video solve of the rig starts every session from the coarse lever-arm grid; the original seeded sessions of
  an already solved Tracker0 definition from that solve (same result on the tested session, slower).
- A session whose provider check is `unchecked` with a high plate RMS takes its own video solve when that is good;
  the original used the video solve consolidated over its Tracker0 definition.

**Stages**
- `qc.sanity` is a short per-session blocker check, not the original dataset audit (structure, marker geometry,
  LFS and batch checks are not part of the release).
- `fit.smplx run` fits only; shapes are the separate `shapes` command. The surface term weight defaults to 1.0,
  the value used for the release.
- The wrist In/Out (pinky side) sign comes from `IN_OUT_SIGN` and GSI arbitration only; the per-session
  ACE-Ego-Hand vote of the original is removed (no released session had ACE output).
- The leg-twist correction (`fit.smplx legs`) is available but not applied by default; the release does not apply it.
- `hands.gsi --stages from-release` rebuilds the GSI input from the released `motions/hands_mano.npz`
  (usable frames only), so the fingers can be registered again without the GSI delivery. The GSI cloud API driver
  is not included.
- Mocap object poses: primitive priors come from rigid-body file names over the input sessions; per-session issues
  are kept in `object_manifest.json` instead of dataset-level reports.
- `objects calibrate` (marker-to-mesh fit) writes `<work>/objects/<Object>/markers.json`, which overrides the
  released marker calibration.

**Release build**
- Session numbering, `session_map.csv` and the splits come from the input release; nothing is renumbered.
- `annotations.json` is taken from the input (the vendor annotation files are not released), with times recomputed
  from this run's video clock. Instructions come from `metadata/primitives.json`.
- `raw/`, `videos/`, `calibration/` and `objects/` are linked from the input (hardlink, symlink across file systems,
  or `--copy`).

**Not in this repository**: GSI API driver, dataset audits, storage/upload tooling, retargeting, website renders.
