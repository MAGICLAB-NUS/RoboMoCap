"""Fisheye stereo rectification for a RoboCap camera pair (Kalibr equidistant model).

Builds rectification maps for a pair (default: left_eye/right_eye) so a stereo network
can produce metric depth in the rectified left camera. Depth maps back to the original
left camera through R1 (rectified <- original).
"""
import json
import os
from pathlib import Path

import cv2
import numpy as np

# headset calibration of the input release (robomocap.objects.track sets ROBOMOCAP_DATA)
CALIB = Path(os.environ.get("ROBOMOCAP_DATA", Path(__file__).resolve().parents[3] / "data" / "dataset")) / "calibration"


def load_cam(device: str, name: str):
    c = json.loads((CALIB / device / "camera_calibration_server.json").read_text())["cameras"][name]
    i = c["intrinsics"]
    K = np.array([[i["fx"], 0, i["cx"]], [0, i["fy"], i["cy"]], [0, 0, 1]], float)
    D = np.array(c["distortion_coeffs"], float).reshape(4, 1)
    T_cam_imu = np.array(c["extrinsics"]["T_cam_imu"], float)
    return K, D, T_cam_imu, (i["width"], i["height"])


class StereoRig:
    def __init__(self, device, left="left_eye", right="right_eye", scale=0.5, fov_scale=1.0, pitch_deg=0.0):
        """pitch_deg rotates both rectified views about the baseline (epipolar lines stay horizontal), moving which
        part of the fisheye image lands at the rectified centre; positive values tilt the view away from the
        bottom of the image. Not needed for depth accuracy: on carried boxes with verified mocap meshes, stereo
        at pitch 0 was within 1-3 cm for both head pairs."""
        K1, D1, T1, size = load_cam(device, left)
        K2, D2, T2, _ = load_cam(device, right)
        T_r_l = T2 @ np.linalg.inv(T1)  # left cam -> right cam
        R, t = T_r_l[:3, :3], T_r_l[:3, 3]
        self.size = (int(size[0] * scale), int(size[1] * scale))
        R1, R2, P1, P2, Q = cv2.fisheye.stereoRectify(
            K1, D1, K2, D2, size, R, t, flags=cv2.CALIB_ZERO_DISPARITY,
            newImageSize=self.size, balance=0.0, fov_scale=fov_scale)
        if pitch_deg:
            a = np.radians(pitch_deg)                 # rectified y points down: rotate the view towards +y
            Rx = np.array([[1, 0, 0], [0, np.cos(a), np.sin(a)], [0, -np.sin(a), np.cos(a)]])
            R1, R2 = Rx @ R1, Rx @ R2
        self.pitch_deg = pitch_deg
        self.m1 = cv2.fisheye.initUndistortRectifyMap(K1, D1, R1, P1, self.size, cv2.CV_32FC1)
        self.m2 = cv2.fisheye.initUndistortRectifyMap(K2, D2, R2, P2, self.size, cv2.CV_32FC1)
        self.K1, self.D1, self.R1, self.P1 = K1, D1, R1, P1
        self.K_rect = P1[:3, :3].copy()
        self.baseline = float(np.linalg.norm(t))
        self.T_cam_imu_left = T1

    def rectify(self, img_l, img_r):
        return (cv2.remap(img_l, *self.m1, cv2.INTER_LINEAR),
                cv2.remap(img_r, *self.m2, cv2.INTER_LINEAR))

    def depth_from_disparity(self, disp):
        d = np.zeros_like(disp, np.float32)
        ok = disp > 0.5
        d[ok] = self.K_rect[0, 0] * self.baseline / disp[ok]
        return d

    def T_left_rect(self):
        """Pose of the rectified-left frame in the original left camera frame."""
        T = np.eye(4)
        T[:3, :3] = self.R1.T
        return T
