"""Timed wrist and jaw targets at the simulator's 100 Hz."""
from copy import copy

import numpy as np
from scipy.interpolate import CubicHermiteSpline, PchipInterpolator
from scipy.spatial.transform import Rotation

from engine.franka import SPEED
from engine.pose import UMI_TO_CANON

POINTS, SECONDS = 1000, 900
WAY, TURN, SHORT = .0013, np.radians(.187), 50          # default pace per tick and minimum ticks
# Franka Emika Robot, https://frankarobotics.github.io/docs/robot_specifications.html
LINEAR, ANGULAR, JAW = 1.7, 2.5, .1                     # m/s, rad/s, m/s
ACCEL = np.array([15, 7.5, 10, 12.5, 15, 20, 20])       # rad/s²


def curve(t, poses, velocity=0):
    """Monotone cubic through positions, signed quaternions and openings. Initial derivative in pose units per second."""
    if np.all(np.diff(t) == 1):
        return poses
    slope = PchipInterpolator(t, poses)(t, 1)
    slope[0], slope[-1] = np.asarray(velocity)/100, 0
    sample = np.arange(min(int(np.ceil(t[-1]-1e-9)), 100*SECONDS)+1)
    p = CubicHermiteSpline(t, poses, slope)(np.minimum(sample, t[-1]))
    q = p[..., 3:7]
    q /= np.linalg.norm(q, axis=-1, keepdims=True)
    return p


def rates(v, speed, accel):
    """Time scale per tick from speed and acceleration, including starting and stopping."""
    a = np.diff(v, axis=0, prepend=np.zeros_like(v[:1]), append=np.zeros_like(v[:1]))
    norm = lambda x: np.linalg.norm(x, axis=1) if np.isscalar(speed) else np.abs(x).max(1)
    r = np.sqrt(norm(a*100/accel))
    return np.maximum(norm(v/speed), np.maximum(r[:-1], r[1:]))


def stretch(p, arm, lib):
    v = np.diff(p, axis=0)*100
    scale = np.maximum(rates(v[:, :3], LINEAR, 13), abs(v[:, 7])/JAW)
    scale = np.maximum(scale, rates(2*v[:, 3:7], ANGULAR, 25))
    if arm is not None:
        # Hold joints at their stops in the preview. Switching between clipping
        # and holding can jerk the elbow even when the hand stands still.
        preview = copy(arm)
        preview.q, preview.speed = arm.q.copy(), 1000.
        if hasattr(arm, 'k'):
            preview.k = arm.k.copy()
        q = preview.along(p[:, None, None], lib, hold=True)[:, 0, 2:9, 7].astype(float)
        scale = np.maximum(scale, rates(np.diff(q, axis=0)*100, SPEED, ACCEL))
    return scale


def move(start, here, waypoints, jaw_max, hz=None, velocity=0):
    """One hand. All offsets count from here."""
    w = np.array([list(p)+[None]*(7-len(p)) for p in waypoints], float)
    poses = np.tile(start, (len(w)+1, 1))
    wrist = Rotation.from_quat(here[3:7])
    poses[1:, :3] = here[:3]+np.clip(w[:, :3], -400, 400) @ UMI_TO_CANON @ wrist.as_matrix().T/1000
    angles = np.clip(w[:, 3:6], -180, 180)
    q = poses[:, 3:7]
    q[1:] = (wrist*Rotation.from_euler('XYZ', angles @ UMI_TO_CANON, degrees=True)).as_quat()
    # Near 180° honour the requested direction, even if tracking error made the other way shorter.
    r = Rotation.from_quat(q)
    delta = (r[:-1].inv()*r[1:]).as_quat()
    said = np.diff(angles, axis=0, prepend=0) @ UMI_TO_CANON
    half = (abs(delta[:, 3]) < .132) & (abs(said).max(1) <= 180)
    sign = np.where(half, (delta[:, :3]*said).sum(1), delta[:, 3])
    q[1:] *= np.cumprod(np.where(sign < 0, -1, 1))[:, None]
    width = np.r_[start[7], np.clip(w[:, 6]/1000, 0, jaw_max)]
    poses[:, 7] = width[np.maximum.accumulate(np.where(np.isnan(width), 0, np.arange(len(width))))]
    if hz is None:
        travel = np.linalg.norm(np.diff(poses[:, :3], axis=0), axis=1)
        angle = 2*np.arccos(np.clip((q[:-1]*q[1:]).sum(1), -1, 1))
        pace = np.maximum(np.maximum(travel/WAY, angle/TURN), np.maximum(SHORT, abs(np.diff(poses[:, 7]))*100/JAW))
        t = np.cumsum(np.r_[0, np.ceil(pace)])
    else:
        if not .1 <= hz <= 100:
            raise ValueError('hz must be 0.1 to 100 waypoints per second')
        t = np.arange(len(poses))*100/hz
    return t, poses, velocity


def timed(hands, arms, lib):
    """Stretch only fast sections. Both timelines keep the same clock through a slowdown."""
    for attempt in range(14):
        paths = [curve(*hand) for hand in hands]
        scale = np.ones(max(map(len, paths))-1)
        for p, arm in zip(paths, arms):
            if len(p) > 1:
                v = scale[:len(p)-1]
                np.maximum(v, stretch(p, arm, lib), out=v)
        if scale.max() <= 1.00001:
            break
        # Ease into and out of slowdowns. Refit the original points, never a resampled curve.
        scale[scale > 1.00001] *= 1.04
        for t, _, _ in hands:
            if len(t) == 1:
                continue
            cut = np.rint(t).astype(int).clip(max=len(scale))
            cut = np.unique(np.r_[cut, len(scale)])
            scale = np.repeat(np.maximum.reduceat(scale, cut[:-1]), np.diff(cut))
        i = np.arange(len(scale))*(.06/(attempt+1))
        for v in (scale, scale[::-1]):
            v[:] = np.maximum.accumulate(v+i)-i
        clock = np.cumsum(np.r_[0, scale-1])
        hands = [(t+np.interp(t, np.arange(len(clock)), clock), p, v) for t, p, v in hands]
    return [p[1:] for p in paths]
