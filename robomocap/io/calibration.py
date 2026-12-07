"""Headset calibration (calibration/<device>/): Kalibr results.zip, server json, provider mocap extrinsic.

``load_device`` returns {"status", "date", "cams": {view: {w, h, fx, fy, cx, cy, timeshift_s, ...}}} plus
content findings (level, code, msg) used by the sanity stage.
"""

from __future__ import annotations

import json
import re
import zipfile
from functools import lru_cache
from pathlib import Path

import numpy as np

from .session import HEAD_VIEWS as ROBOCAP_VIEWS, file_state

CALIB_IMUS = {"/imu_right_1": "imu_right_1.yaml", "/imu_left_2": "imu_left_2.yaml"}
CALIB_REF_IMU = "/imu_right_1"            # imu0 of every run, so all T_cam_imu share one frame
REPROJ_WARN_PX, REPROJ_FAIL_PX = 0.5, 1.0
TIMESHIFT_WARN_S, TIMESHIFT_FAIL_S = 0.005, 0.020
BASELINE_RANGE_M = (0.03, 0.40)
IMU1_ROT_TOL_DEG, IMU1_POS_TOL_M = 0.5, 0.005


def _rot_angle_deg(Ra: np.ndarray, Rb: np.ndarray) -> float:
    c = (np.trace(Ra.T @ Rb) - 1) / 2
    return float(np.degrees(np.arccos(np.clip(c, -1, 1))))



def load_device(d: Path) -> tuple[dict, list[tuple[str, str, str]]]:
    """Content check of one raw_calibration/<device>/ folder.

    Returns (info, findings). ``info`` carries status, calibration date and per-view
    resolution for the per-session checks; findings are (level, code, msg).
    """
    import yaml

    dev, out = d.name, []
    info: dict = {"status": "ok", "date": None, "cams": {}}
    add = lambda lvl, code, msg: out.append((lvl, code, f"{dev}: {msg}"))

    states = {f.name: file_state(f)[0] for f in d.iterdir() if f.is_file()}
    if any(v == "pointer" for v in states.values()):
        info["status"] = "not downloaded"
        return info, out
    for name, st in states.items():
        if st == "empty":
            add("FAIL", "C_FILES", f"{name} is empty")
    zpath = d / f"{dev}_results.zip"
    if not zpath.is_file():
        info["status"] = "no results.zip"
        add("FAIL", "C_FILES", "no results.zip")
        return info, out
    try:
        zf = zipfile.ZipFile(zpath)
        bad = zf.testzip()
        if bad:
            add("FAIL", "C_FILES", f"results.zip CRC error in {bad}")
    except zipfile.BadZipFile:
        info["status"] = "results.zip corrupt"
        add("FAIL", "C_FILES", "results.zip corrupt")
        return info, out
    names = zf.namelist()
    dates = sorted({f"{zi.date_time[0]:04d}-{zi.date_time[1]:02d}-{zi.date_time[2]:02d}" for zi in zf.infolist()})
    info["date"] = dates[0] if dates else None

    listing = d / f"{dev}_zip_listing.txt"
    if listing.is_file():
        listed = {l.strip() for l in listing.read_text().splitlines() if l.strip()}
        if listed != set(names):
            add("WARN", "C_FILES", f"zip_listing.txt disagrees with results.zip ({len(listed ^ set(names))} names)")
    rc = d / f"{dev}_report_check.json"
    if rc.is_file():
        j = json.loads(rc.read_text())
        if not j.get("exists") or (j.get("file_count") and j["file_count"] != len(names)):
            add("WARN", "C_FILES", f"report_check says exists={j.get('exists')} file_count={j.get('file_count')}, zip has {len(names)}")

    # --- camchain-imucam per run ---
    runs = sorted(n for n in names if n.endswith("-camchain-imucam.yaml"))
    if not runs:
        info["status"] = "zip has no camchain-imucam"
        add("FAIL", "C_COVERAGE", "no camchain-imucam.yaml in results.zip")
        return info, out
    cams: dict[str, dict] = {}
    imu1_poses = []
    for run in runs:
        folder = run.rsplit("/", 1)[0]
        chain = yaml.safe_load(zf.read(run)) or {}
        imu_yaml = next((n for n in names if n.startswith(folder + "/") and n.endswith("-imu.yaml")), None)
        if imu_yaml:
            imus = yaml.safe_load(zf.read(imu_yaml)) or {}
            topic0 = (imus.get("imu0") or {}).get("rostopic")
            if topic0 != CALIB_REF_IMU:
                add("FAIL", "C_REF_IMU", f"{folder}: imu0 is {topic0}, expected {CALIB_REF_IMU}; T_cam_imu frames differ")
            if "imu1" in imus:
                imu1_poses.append((folder, np.array(imus["imu1"]["T_i_b"], float)))
        else:
            add("WARN", "C_REF_IMU", f"{folder}: no -imu.yaml, reference IMU unverifiable")
        # Reprojection errors, indexed by camN within this run.
        reproj = {}
        res = next((n for n in names if n.startswith(folder + "/") and n.endswith("-results-imucam.txt")), None)
        if res:
            for m in re.finditer(r"Reprojection error \(cam(\d+)\) \[px\]:\s+mean ([0-9.eE+-]+)", zf.read(res).decode("utf-8", "replace")):
                reproj[int(m.group(1))] = float(m.group(2))
        cam_only = next((n for n in names if n.startswith(folder + "/") and n.endswith("intrinsic-camchain.yaml")), None)
        cam_only = yaml.safe_load(zf.read(cam_only)) if cam_only else {}

        for key, c in sorted(chain.items()):
            topic = str(c.get("rostopic", ""))
            view = next((v for v in sorted(ROBOCAP_VIEWS, key=len, reverse=True) if f"_{v}/" in topic or topic.endswith(f"_{v}")), None)
            view = view or re.sub(r"^/cam\d+_|/image_raw$", "", topic) or key
            label = f"{view} ({folder.split('_extrinsic')[0].removeprefix('imus_')})"
            if view in cams:
                add("WARN", "C_COVERAGE", f"{view} calibrated in more than one run")
            w, h = (c.get("resolution") or [0, 0])[:2]
            fx, fy, cx, cy = (c.get("intrinsics") or [0, 0, 0, 0])[:4]
            dist = c.get("distortion_coeffs") or []
            idx = int(key[3:]) if key[3:].isdigit() else -1
            cams[view] = {"w": w, "h": h, "fx": fx, "fy": fy, "cx": cx, "cy": cy,
                          "timeshift_s": c.get("timeshift_cam_imu"), "reproj_px": reproj.get(idx), "run": folder}

            if c.get("camera_model") != "pinhole" or c.get("distortion_model") != "equidistant":
                add("FAIL", "C_MODEL", f"{label}: model {c.get('camera_model')}/{c.get('distortion_model')}, expected pinhole/equidistant")
            if len(dist) != 4 or any(abs(k) > 1 for k in dist):
                add("FAIL", "C_INTRINSICS", f"{label}: distortion {dist}")
            if not (w > 0 and h > 0):
                add("FAIL", "C_INTRINSICS", f"{label}: resolution {w}x{h}")
            else:
                if not (0.1 * w < fx < 3 * w and 0.1 * w < fy < 3 * w):
                    add("FAIL", "C_INTRINSICS", f"{label}: focal {fx:.0f}/{fy:.0f} px implausible for width {w}")
                elif abs(fx / fy - 1) > 0.02:
                    add("WARN", "C_INTRINSICS", f"{label}: fx/fy = {fx / fy:.3f}")
                if not (0.3 * w < cx < 0.7 * w and 0.3 * h < cy < 0.7 * h):
                    add("WARN", "C_INTRINSICS", f"{label}: principal point ({cx:.0f}, {cy:.0f}) far from centre of {w}x{h}")
            # Intrinsics should be carried unchanged from the camera-only run.
            ref = next((v for v in (cam_only or {}).values() if v.get("rostopic") == topic), None)
            if ref and not np.allclose(ref.get("intrinsics", []), c.get("intrinsics", []), rtol=1e-6):
                add("WARN", "C_CONSISTENCY", f"{label}: intrinsics differ between camchain and camchain-imucam")

            T = np.array(c.get("T_cam_imu") or np.zeros((4, 4)), float)
            R, t = T[:3, :3], T[:3, 3]
            if np.abs(R.T @ R - np.eye(3)).max() > 1e-6 or abs(np.linalg.det(R) - 1) > 1e-6:
                add("FAIL", "C_EXTRINSICS", f"{label}: T_cam_imu rotation not in SO(3) (det {np.linalg.det(R):.4f})")
            if not np.allclose(T[3], [0, 0, 0, 1]) or np.linalg.norm(t) > 0.5:
                add("FAIL", "C_EXTRINSICS", f"{label}: T_cam_imu translation {np.linalg.norm(t):.3f} m implausible")
            ts = c.get("timeshift_cam_imu")
            if ts is None:
                add("WARN", "C_TIMESHIFT", f"{label}: no timeshift_cam_imu")
            elif abs(ts) > TIMESHIFT_FAIL_S:
                add("FAIL", "C_TIMESHIFT", f"{label}: timeshift {ts * 1000:.1f} ms")
            elif abs(ts) > TIMESHIFT_WARN_S:
                add("WARN", "C_TIMESHIFT", f"{label}: timeshift {ts * 1000:.1f} ms")
            if "T_cn_cnm1" in c:
                b = float(np.linalg.norm(np.array(c["T_cn_cnm1"], float)[:3, 3]))
                cams[view]["baseline_m"] = round(b, 4)
                if not BASELINE_RANGE_M[0] < b < BASELINE_RANGE_M[1]:
                    add("WARN", "C_BASELINE", f"{label}: stereo baseline {b * 1000:.0f} mm")
            rp = reproj.get(idx)
            if rp is None:
                add("WARN", "C_REPROJ", f"{label}: reprojection error not found in results")
            elif rp > REPROJ_FAIL_PX:
                add("FAIL", "C_REPROJ", f"{label}: mean reprojection {rp:.2f} px")
            elif rp > REPROJ_WARN_PX:
                add("WARN", "C_REPROJ", f"{label}: mean reprojection {rp:.2f} px")

    missing = [v for v in ROBOCAP_VIEWS if v not in cams]
    if missing:
        add("FAIL", "C_COVERAGE", f"head cameras without calibration: {', '.join(missing)}")
    for topic, fname in CALIB_IMUS.items():
        if not any(n.endswith(f"imus_intrinsic/{fname}") for n in names):
            add("WARN", "C_COVERAGE", f"no IMU intrinsics {fname}")

    # imu_left relative to imu_right is estimated in every run; runs should agree.
    if len(imu1_poses) > 1:
        base_f, base = imu1_poses[0]
        for f, T in imu1_poses[1:]:
            da = _rot_angle_deg(base[:3, :3], T[:3, :3])
            dp = float(np.linalg.norm(base[:3, 3] - T[:3, 3]))
            if da > IMU1_ROT_TOL_DEG or dp > IMU1_POS_TOL_M:
                add("WARN", "C_CONSISTENCY", f"imu_left pose {f} vs {base_f}: {da:.2f} deg, {dp * 1000:.1f} mm "
                    f"(matters only when using imu_left in the rig frame)")

    # The server JSON must carry the same numbers as the zip (two sources of truth).
    sj = d / "camera_calibration_server.json"
    if sj.is_file():
        try:
            server = json.loads(sj.read_text()).get("cameras", {})
        except json.JSONDecodeError:
            server = {}
            add("FAIL", "C_FILES", "camera_calibration_server.json unparseable")
        for view, c in cams.items():
            sv = server.get(view)
            if not sv:
                add("WARN", "C_CONSISTENCY", f"{view}: absent from camera_calibration_server.json")
                continue
            si = sv.get("intrinsics", {})
            if not np.allclose([si.get(k, np.nan) for k in ("fx", "fy", "cx", "cy")],
                               [c["fx"], c["fy"], c["cx"], c["cy"]], rtol=1e-9):
                add("FAIL", "C_CONSISTENCY", f"{view}: intrinsics in server json differ from results.zip")
            if (si.get("width"), si.get("height")) != (c["w"], c["h"]):
                add("FAIL", "C_CONSISTENCY", f"{view}: resolution in server json differs from results.zip")

    info["cams"] = cams
    if imu1_poses:
        info["imu1_R"] = imu1_poses[0][1][:3, :3].tolist()
    if any(l == "FAIL" for l, _, _ in out):
        info["status"] = "invalid"
    return info, out


# ------------------------------------------------------------------ dataset-level checks


@lru_cache(None)
def device_info(cal_root: Path, dev: str) -> dict:
    """Parsed calibration of one device (cached); status 'no folder' if absent."""
    d = Path(cal_root) / str(dev)
    if not d.is_dir():
        return {"status": "no folder", "date": None, "cams": {}}
    return load_device(d)[0]


def server_cameras(cal_root: Path, dev: str) -> dict | None:
    """camera_calibration_server.json 'cameras' block (intrinsics + T_cam_imu per view)."""
    p = Path(cal_root) / str(dev) / "camera_calibration_server.json"
    return json.loads(p.read_text())["cameras"] if p.is_file() else None
