# Hands (optional)

Finger articulation on top of the SMPL-X body fit. The body fit owns the wrist; a hand tracker only supplies the
15 finger rotations per hand (`robomocap.hands.register`). Run after sync, rig, canonical and the SMPL-X fit.

| Module | What | Environment |
|---|---|---|
| `robomocap.hands.gsi` | import a GSI hand-tracking delivery (or the released hands) -> `gsi_hand/head/hands.npz`, `gsi_hand/hands_mano.npz`, `gsi_hand/slam.npz` | processing env + `rerun-sdk>=0.38` |
| `robomocap.hands.ace` | ACE-Ego-Hand on the eye cameras -> `ace_ego_hand/<cam>/hands.npz` | ACE-Ego-Hand env (GPU, ~48 GB) |
| `robomocap.hands.register` | fingers from `--source gsi` or `--source ace` into `smplx.npz` | processing env + `torch`, `smplx`, SMPL-X model files |

## GSI (released hands)

The released `motions/hands_mano.npz`, `cameras/slam.npz` and the fingers in `motions/smplx.npz` come from
GSI hand tracking v2, a commercial cloud service. Each session's head videos and headset calibration were sent to
GSI; the batch delivery per session is `hand/hand_v2_outputs.tar` (holds `hand/save_rerun/hands.rrd` and GSI's
online calibration) and `slam/trajectory.txt`. This repository does not call GSI; with a delivery in hand:

```bash
python -m robomocap.hands.gsi <session> --bundle <delivery dir>       # extract, export, release
python -m robomocap.hands.register <session> --source gsi
```

Without a delivery, the released hands can be registered again (reproduces the released fingers on the sessions
that have `motions/hands_mano.npz`):

```bash
python -m robomocap.hands.gsi <session> --stages from-release       # head/hands.npz from motions/hands_mano.npz
python -m robomocap.hands.register <session> --source gsi
```

`<delivery dir>` holds `hand/hand_v2_outputs.tar` (or its extracted `hand/` tree), optionally
`hand/gsi-batch-result.json`, `slam/gsi-batch-result.json`, `slam/trajectory.txt`.

## ACE-Ego-Hand (reproducible alternative)

```bash
git clone https://github.com/ggxxii/ACE-Ego-Hand.git third_party/ACE-Ego-Hand
cd third_party/ACE-Ego-Hand && git checkout 59da83b58d58c3041b9ee0b35b5054866e33a990
git apply ../../robomocap/hands/ace_ego_hand.patch       # streamed VAE encode (--encode_w), low-memory load
# follow the ACE-Ego-Hand README for its environment and checkpoints (ace_ego_hand_k.pt), then in that env:
pip install -e /path/to/RoboMoCap --no-deps                # robomocap needs only numpy/opencv here
export ROBOMOCAP_ACE_DIR=$PWD                              # default <repo>/third_party/ACE-Ego-Hand
python -m robomocap.hands.ace <session> --cams left_eye,right_eye --stages rectify,infer,export
python -m robomocap.hands.register <session> --source ace   # processing env
```

`ROBOMOCAP_ACE_PYTHON` sets the interpreter for ACE's `infer_video.py` (default: the current one).
About 25 min per camera on an RTX 8000. ACE hands are not what the release ships; expect different finger poses.
