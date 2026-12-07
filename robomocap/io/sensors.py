"""Device sensor sqlite (.db): accelerometer, gyroscope, magnetometer on the device clock."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import numpy as np

GYRO_LSB_PER_DPS = 65.536
ACCEL_LSB_PER_G = 8192.0
G = 9.80665
CLIP_RAD_S = 13.96  # 800 deg/s, removes Tracker0 solve glitches


def db_vectors(db: Path, table: str, cols: str = "x,y,z") -> tuple[np.ndarray, np.ndarray]:
    """(t_s, raw xyz) from a sensor table, device clock, sorted by timestamp."""
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    try:
        rows = np.array(con.execute(f"select timestamp,{cols} from {table} order by timestamp").fetchall(), float)
    finally:
        con.close()
    if rows.size == 0:
        return np.zeros(0), np.zeros((0, 3))
    return rows[:, 0] / 1e9, rows[:, 1:]
