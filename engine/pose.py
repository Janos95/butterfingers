"""Convert rotations and apply relative hand movements."""
from __future__ import annotations

import math

import numpy as np

UMI_TO_CANON = np.diag([1.0, -1.0, -1.0])


# ---------------------------------------------------------------------------
# Quaternion & SE(3) math (xyzw)
# ---------------------------------------------------------------------------
def quat_to_rot(q: np.ndarray) -> np.ndarray:
    x, y, z, w = q / max(np.linalg.norm(q), 1e-12)
    return np.array([
        [1 - 2*(y*y + z*z), 2*(x*y - z*w),     2*(x*z + y*w)],
        [2*(x*y + z*w),     1 - 2*(x*x + z*z), 2*(y*z - x*w)],
        [2*(x*z - y*w),     2*(y*z + x*w),     1 - 2*(x*x + y*y)],
    ], dtype=np.float64)


def rot_to_quat(R: np.ndarray) -> np.ndarray:
    tr = R[0, 0] + R[1, 1] + R[2, 2]
    if tr > 0:
        s = 2.0 * math.sqrt(tr + 1.0)
        q = np.array([(R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s, 0.25 * s])
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = 2.0 * math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2])
        q = np.array([0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s, (R[2, 1] - R[1, 2]) / s])
    elif R[1, 1] > R[2, 2]:
        s = 2.0 * math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2])
        q = np.array([(R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s, (R[0, 2] - R[2, 0]) / s])
    else:
        s = 2.0 * math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1])
        q = np.array([(R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s, (R[1, 0] - R[0, 1]) / s])
    return q / max(np.linalg.norm(q), 1e-12)


def rot_to_euler_xyz_deg(R: np.ndarray) -> np.ndarray:
    sy = max(-1.0, min(1.0, float(R[0, 2])))
    pitch = math.asin(sy)
    if abs(abs(sy) - 1.0) > 1e-6:
        roll = math.atan2(-R[1, 2], R[2, 2])
        yaw = math.atan2(-R[0, 1], R[0, 0])
    else:
        roll = math.atan2(R[2, 1], R[1, 1])
        yaw = 0.0
    return np.degrees([roll, pitch, yaw])


def euler_xyz_deg_to_rot(rpy_deg: np.ndarray) -> np.ndarray:
    rx, ry, rz = np.radians(rpy_deg)
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return Rx @ Ry @ Rz


def slerp(q0: np.ndarray, q1: np.ndarray, t: float) -> np.ndarray:
    q0 = q0 / max(np.linalg.norm(q0), 1e-12)
    q1 = q1 / max(np.linalg.norm(q1), 1e-12)
    dot = float(np.dot(q0, q1))
    if dot < 0:
        q1 = -q1
        dot = -dot
    if dot > 0.9995:
        q = q0 + t * (q1 - q0)
        return q / max(np.linalg.norm(q), 1e-12)
    th0 = math.acos(max(-1.0, min(1.0, dot)))
    s0 = math.sin((1 - t) * th0) / math.sin(th0)
    s1 = math.sin(t * th0) / math.sin(th0)
    return s0 * q0 + s1 * q1


def rel_delta_tcp(pose0: np.ndarray, pose1: np.ndarray, digits=1) -> list[float]:
    """Compute relative [dx_mm, dy_mm, dz_mm, droll_deg, dpitch_deg, dyaw_deg] in pose0's CANONICAL image-aligned TCP frame (+X right, +Y down, +Z forward)."""
    R0 = quat_to_rot(pose0[3:7]) @ UMI_TO_CANON
    R1 = quat_to_rot(pose1[3:7]) @ UMI_TO_CANON
    dp_local_mm = 1000.0 * (R0.T @ (pose1[:3] - pose0[:3]))
    dR = R0.T @ R1
    drpy_deg = rot_to_euler_xyz_deg(dR)
    return [round(float(v), digits) for v in (*dp_local_mm, *drpy_deg)]


def apply_rel_delta_tcp(pose0: np.ndarray, delta: list[float]) -> np.ndarray:
    """Invert rel_delta_tcp: apply canonical image-aligned TCP delta [dx,dy,dz,dr,dp,dy] back to raw UMI pose0."""
    R0_canon = quat_to_rot(pose0[3:7]) @ UMI_TO_CANON
    p1 = pose0[:3] + R0_canon @ (np.array(delta[:3], dtype=np.float64) / 1000.0)
    R1_canon = R0_canon @ euler_xyz_deg_to_rot(np.array(delta[3:6], dtype=np.float64))
    R1_umi = R1_canon @ UMI_TO_CANON  # UMI_TO_CANON is its own inverse
    q1 = rot_to_quat(R1_umi)
    if np.dot(q1, pose0[3:7]) < 0:
        q1 = -q1
    return np.concatenate([p1, q1])
