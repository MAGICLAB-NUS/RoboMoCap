"""Process one session of the HF release from raw/ to the released motions, cameras and sensors.

Runs each stage as `python -m robomocap.<module>` and times it. Core stages run in the processing env;
optional stages run with the interpreter of their own env (env vars below) and only when asked for.

Core (default, in order):
    sanity    robomocap.qc.sanity          blockers stop the run (--ignore-blockers to continue)
    sync      robomocap.sync.run           one time base -> <work>/<session>/
    rig       robomocap.calib.rig          provider calibration + gyro gate, video solve fallback
    canon     robomocap.calib.canonical    Z-up metres, levelled per capture block, camera poses
    gsi       robomocap.hands.gsi          GSI hands: --gsi-bundle DIR imports a delivery; otherwise the released
                                           motions/hands_mano.npz is reused when the session has one
    smplx     robomocap.fit.smplx run      SMPL-X fit, participant shape, wrist correction
    relabel   robomocap.fit.relabel        undo Nokov wrist/hand In/Out label swaps found on that fit (IMU, GSI
                                           evidence); refits SMPL-X when anything was relabelled
    body1     robomocap.fit.smplx body1    second person of HH takes (skipped without a solved Body1)
    hands     robomocap.hands.register     finger articulation onto SMPL-X (needs a gsi or ace stage output)
    objects   robomocap.export.objects     object poses from the mocap rigid bodies
    export    robomocap.export.mocap       markers.npz, skeleton.npz
Optional:
    ace       robomocap.hands.ace          ACE-Ego-Hand on the eye cameras   (ROBOMOCAP_ACE_PYTHON)
    vision    robomocap.objects.track      --object / --pushed: WAPR tracking (ROBOMOCAP_WAPR_PYTHON, GPU)
    scene     robomocap.scene.reconstruct  MapAnything static scene         (ROBOMOCAP_SCENE_PYTHON, GPU)

Build the release afterwards with python -m robomocap.scripts.build_release.

    python -m robomocap.scripts.preprocess_session actions/locomotion_primitives/P01/session_013
    python -m robomocap.scripts.preprocess_session 20260908/P01/20260908_123019_session169 --from smplx
    python -m robomocap.scripts.preprocess_session <session> --gsi-bundle /path/to/delivery --scene
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from .. import paths
from ..io.session import discover

CORE = ("sanity", "sync", "rig", "canon", "gsi", "smplx", "relabel", "body1", "hands", "objects", "export")
ORDER = ("sanity", "sync", "rig", "canon", "gsi", "ace", "smplx", "relabel", "body1", "hands", "objects",
         "vision", "scene", "export")
PYTHON = {"ace": "ROBOMOCAP_ACE_PYTHON", "vision": "ROBOMOCAP_WAPR_PYTHON", "scene": "ROBOMOCAP_SCENE_PYTHON"}


class Runner:
    def __init__(self, log_dir: Path):
        self.log_dir, self.times = log_dir, {}

    def __call__(self, stage: str, module: str, args: list, check: bool = True) -> int:
        py = os.environ.get(PYTHON.get(stage, ""), sys.executable)
        cmd = [py, "-m", module] + [str(a) for a in args]
        self.log_dir.mkdir(parents=True, exist_ok=True)
        print("$", shlex.join(cmd), flush=True)
        t0 = time.time()
        with open(self.log_dir / f"{stage}.log", "a") as log:
            log.write(f"\n$ {shlex.join(cmd)}\n")
            log.flush()
            p = subprocess.Popen(cmd, cwd=paths.ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
            for line in p.stdout:
                sys.stdout.write(line)
                log.write(line)
            rc = p.wait()
        self.times[stage] = self.times.get(stage, 0.0) + time.time() - t0
        if check and rc != 0:
            raise SystemExit(f"{module} exited with {rc} (log: {self.log_dir / f'{stage}.log'})")
        return rc


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("session", help="release path or original <date>/<primitive>/<session>")
    ap.add_argument("--data", type=Path, default=paths.DATA)
    ap.add_argument("--work", type=Path, default=paths.WORK)
    ap.add_argument("--stages", help=f"comma list from {ORDER}; default: core stages plus the optional ones asked for")
    ap.add_argument("--from", dest="start", choices=ORDER, help="run from this stage on")
    ap.add_argument("--force", action="store_true", help="redo sync and the SMPL-X fit")
    ap.add_argument("--ignore-blockers", action="store_true")
    ap.add_argument("--device", help="SMPL-X fit device (default cuda if available)")
    ap.add_argument("--gsi-bundle", type=Path, help="GSI delivery dir for this session (enables the gsi stage)")
    ap.add_argument("--ace", action="store_true", help="run ACE-Ego-Hand and register its fingers when there is no GSI")
    ap.add_argument("--object", help="vision: carried object scan, e.g. LittleBox")
    ap.add_argument("--pushed", help="vision: pushed object scan, e.g. PlatformTrolly")
    ap.add_argument("--on-pushed", help="vision: '<scan>:<count>' identical objects riding on the pushed one")
    ap.add_argument("--scene", action="store_true", help="run the scene reconstruction")
    ap.add_argument("--extra", action="append", default=[], metavar="STAGE=ARGS",
                    help="extra args for one stage, e.g. --extra 'scene=--stride-s 0.5'")
    a = ap.parse_args()

    data, work = a.data.resolve(), a.work.resolve()
    rels = discover(data, [a.session])
    if len(rels) != 1:
        raise SystemExit(f"{a.session!r} matches {len(rels)} sessions under {data}; give exactly one")
    rel = rels[0]
    wanted = set(CORE) | ({"ace"} if a.ace else set()) \
        | ({"vision"} if (a.object or a.pushed) else set()) | ({"scene"} if a.scene else set())
    stages = [s for s in ORDER if s in (set(a.stages.split(",")) if a.stages else wanted)]
    if a.start:
        stages = [s for s in stages if ORDER.index(s) >= ORDER.index(a.start)]
    extra = {}
    for e in a.extra:
        k, _, v = e.partition("=")
        extra[k] = shlex.split(v)
    common = ["--data", data, "--work", work]
    force = ["--force"] if a.force else []
    sess = work / rel
    run = Runner(sess / "logs")
    t_start, failed, notes = time.time(), None, {}

    stage = None
    try:
        for stage in stages:
            print(f"\n===== {stage} =====", flush=True)
            t0 = time.time()
            x = extra.get(stage, [])
            if stage == "sanity":
                rep = sess / "logs" / "sanity.json"
                rep.parent.mkdir(parents=True, exist_ok=True)
                rc = run(stage, "robomocap.qc.sanity", [rel, "--data", data, "--report", rep] + x, check=False)
                if rc and not a.ignore_blockers:
                    raise SystemExit("blockers found (see above); --ignore-blockers to continue")
            elif stage == "sync":
                run(stage, "robomocap.sync.run", [rel, *common, "--jobs", 1] + force + x)
                if not (sess / "meta.json").is_file():
                    raise SystemExit("sync wrote no meta.json (see above for the reason)")
            elif stage == "rig":
                run(stage, "robomocap.calib.rig", [rel, *common, "--jobs", 1] + x)
            elif stage == "canon":
                run(stage, "robomocap.calib.canonical", ["run", rel, *common, "--jobs", 1] + x)
            elif stage == "gsi":
                if a.gsi_bundle:
                    run(stage, "robomocap.hands.gsi", [rel, *common, "--bundle", a.gsi_bundle] + x)
                elif (data / rel / "motions" / "hands_mano.npz").is_file():
                    run(stage, "robomocap.hands.gsi", [rel, *common, "--stages", "from-release"] + x)
                else:
                    print("gsi: no delivery given and no released hands for this session, skipped")
            elif stage == "ace":
                run(stage, "robomocap.hands.ace", [rel, *common, "--stages", "rectify,infer,export"] + x)
            elif stage == "relabel":
                applied = sess / "logs" / "relabel_applied.txt"
                applied.unlink(missing_ok=True)
                run(stage, "robomocap.fit.relabel", [rel, *common, "--applied-list", applied] + x)
                if applied.is_file() and applied.read_text().strip():
                    print("relabel: markers changed, refitting SMPL-X")
                    run(stage, "robomocap.fit.smplx", ["run", rel, *common, "--force"]
                        + (["--device", a.device] if a.device else []) + extra.get("smplx", []))
            elif stage == "smplx":
                run(stage, "robomocap.fit.smplx", ["run", rel, *common] + (["--device", a.device] if a.device else []) + force + x)
            elif stage == "body1":
                if not (sess / "mocap_body1_zup.npz").is_file():
                    print("body1: no solved second person, skipped")
                    continue
                run(stage, "robomocap.fit.smplx", ["body1", rel, *common] + (["--device", a.device] if a.device else []) + force + x)
            elif stage == "hands":
                if (sess / "gsi_hand" / "head" / "hands.npz").is_file():
                    src = ["--source", "gsi"]
                elif (sess / "ace_ego_hand").is_dir():
                    src = ["--source", "ace", "--cameras", "left_eye,right_eye"]
                else:
                    print("hands: no GSI or ACE hand tracking for this session, skipped")
                    continue
                run(stage, "robomocap.hands.register", [rel, *common] + src + x)
            elif stage == "objects":
                run(stage, "robomocap.export.objects", ["run", rel, *common, "--workers", 1] + x)
            elif stage == "vision":
                objs = (["--object", a.object] if a.object else []) + (["--pushed", a.pushed] if a.pushed else []) \
                    + ([f"--on-pushed={a.on_pushed}"] if a.on_pushed else [])
                run(stage, "robomocap.objects.track", [rel, *common, *objs] + x)
            elif stage == "scene":
                run(stage, "robomocap.scene.reconstruct", [rel, *common]
                    + (["--tracked-objects"] if (sess / "objects").is_dir() else []) + x)
            elif stage == "export":
                run(stage, "robomocap.export.mocap", [rel, *common, "--jobs", 1] + x)
            print(f"----- {stage}: {time.time() - t0:.1f} s", flush=True)
    except SystemExit as e:
        failed = f"{stage}: {e}"
        print(f"FAILED {failed}", flush=True)

    total = time.time() - t_start
    print("\nstage        time")
    for s, t in run.times.items():
        print(f"  {s:9} {t:8.1f} s  ({t / 60:5.1f} min)")
    print(f"  {'total':9} {total:8.1f} s  ({total / 60:5.1f} min)")
    if sess.is_dir():
        tf = sess / "preprocess_timing.json"
        old = json.loads(tf.read_text()) if tf.is_file() else {"runs": []}
        old["runs"].append({"finished_utc": datetime.now(timezone.utc).isoformat(), "stages": stages,
                            "seconds": {k: round(v, 1) for k, v in run.times.items()},
                            "total_s": round(total, 1), "failed": failed, "notes": notes})
        tf.write_text(json.dumps(old, indent=1, default=str) + "\n")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
