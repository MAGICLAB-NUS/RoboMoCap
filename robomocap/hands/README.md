# Hands (optional)

Finger articulation on top of the SMPL-X body fit. The body fit owns the wrist; a hand tracker only supplies the
15 finger rotations per hand (`robomocap.hands.register`). Run after sync, rig, canonical and the SMPL-X fit.

| Module | What | Environment |
|---|---|---|
| `robomocap.hands.gsi` | import a GSI hand-tracking delivery (or the released hands) -> `gsi_hand/head/hands.npz`, `gsi_hand/hands_mano.npz`, `gsi_hand/slam.npz` | processing env + `rerun-sdk>=0.38` |
| `robomocap.hands.register` | GSI fingers into `smplx.npz` | processing env + `torch`, `smplx`, SMPL-X model files |

## GSI (released hands)

The released `motions/hands_mano.npz`, `cameras/slam.npz` and the fingers in `motions/smplx.npz` come from
GSI hand tracking v2, a commercial cloud service. Each session's head videos and headset calibration were sent to
GSI; the batch delivery per session is `hand/hand_v2_outputs.tar` (holds `hand/save_rerun/hands.rrd` and GSI's
online calibration) and `slam/trajectory.txt`. This repository does not call GSI; with a delivery in hand:

```bash
python -m robomocap.hands.gsi <session> --bundle <delivery dir>       # extract, export, release
python -m robomocap.hands.register <session>
```

Without a delivery, the released hands can be registered again (reproduces the released fingers on the sessions
that have `motions/hands_mano.npz`):

```bash
python -m robomocap.hands.gsi <session> --stages from-release       # head/hands.npz from motions/hands_mano.npz
python -m robomocap.hands.register <session>
```

`<delivery dir>` holds `hand/hand_v2_outputs.tar` (or its extracted `hand/` tree), optionally
`hand/gsi-batch-result.json`, `slam/gsi-batch-result.json`, `slam/trajectory.txt`.

