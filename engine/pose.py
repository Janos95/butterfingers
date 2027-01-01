"""Convert rotations and apply relative hand movements."""
from __future__ import annotations

import math

import numpy as np

UMI_TO_CANON = np.diag([1.0, -1.0, -1.0])


# ---------------------------------------------------------------------------
# Quaternion & SE(3) math (xyzw)
# ---------------------------------------------------------------------------
def quat_mat(q):
    """xyzw quaternion (4,) or (..., 4) -> 3x3 rotation matrix."""
    q = np.asarray(q)
    x, y, z, w = np.moveaxis(q, -1, 0)
    return np.stack([1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w),
                     2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w),
                     2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)], -1).reshape(*q.shape[:-1], 3, 3)


def mat_quat(m):
    """3x3 rotation matrix (3, 3) or (..., 3, 3) -> xyzw quaternion."""
    r = np.asarray(m)
    xx, yy, zz = r[..., 0, 0], r[..., 1, 1], r[..., 2, 2]
    d = np.stack([1+xx-yy-zz, 1-xx+yy-zz, 1-xx-yy+zz, 1+(xx+yy+zz)], -1)
    q = np.stack([np.stack([d[..., 0], r[..., 0, 1]+r[..., 1, 0], r[..., 0, 2]+r[..., 2, 0], r[..., 2, 1]-r[..., 1, 2]], -1),
                  np.stack([r[..., 0, 1]+r[..., 1, 0], d[..., 1], r[..., 1, 2]+r[..., 2, 1], r[..., 0, 2]-r[..., 2, 0]], -1),
                  np.stack([r[..., 0, 2]+r[..., 2, 0], r[..., 1, 2]+r[..., 2, 1], d[..., 2], r[..., 1, 0]-r[..., 0, 1]], -1),
                  np.stack([r[..., 2, 1]-r[..., 1, 2], r[..., 0, 2]-r[..., 2, 0], r[..., 1, 0]-r[..., 0, 1], d[..., 3]], -1)], -2)
    q = np.take_along_axis(q, d.argmax(-1)[..., None, None], -2)[..., 0, :]
    return q/(np.linalg.norm(q) if q.ndim == 1 else np.linalg.norm(q, axis=-1, keepdims=True))


def quat_to_rot(q: np.ndarray) -> np.ndarray:
    return quat_mat(q / max(np.linalg.norm(q), 1e-12))


rot_to_quat = mat_quat


def rot_x(deg):
    a = np.radians(deg)
    return np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]], float)


def rot_y(deg):
    a = np.radians(deg)
    return np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]], float)


def rot_z(deg):
    a = np.radians(deg)
    return np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]], float)


def axis_mat(axis, deg):
    a = np.radians(deg)/2
    return quat_mat(np.r_[np.asarray(axis, float)*np.sin(a), np.cos(a)])


def yaw_quat(deg):
    a = np.radians(deg)/2
    return [0., 0., float(np.sin(a)), float(np.cos(a))]


def local_place(origin, yaw=0.):
    """Callable at(x, y, z=0.) placing local coordinates in a yawed frame at `origin`."""
    o, r = np.asarray(origin, float), rot_z(yaw)
    return lambda x, y, z=0.: (o+r @ [x, y, z]).tolist()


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
    rx, ry, rz = rpy_deg
    return rot_x(rx) @ rot_y(ry) @ rot_z(rz)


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
