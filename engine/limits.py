"""Decode solver warnings and flag runaway motion."""
import numpy as np

RUNAWAY = 128                 # diagnostic bit after the seven contact-list bits
BROKEN = 1 << 9                # GPU stopped this copy
SOLVE_LIMIT = 1 << 11          # accepted solve stalled or reached the Newton budget before convergence
SOLVE_FAILED = 1 << 12         # nonfinite or impulse imbalance above .01 m/s or 1 rad/s
SOLVE_RECOVERED = 1 << 13      # a retry or finer tick succeeded
PCG_LIMIT = 1 << 14           # mesh linear solve reached its safety limit or broke down
SOLVE_WARNINGS = SOLVE_LIMIT | SOLVE_RECOVERED
FATAL = RUNAWAY | BROKEN | SOLVE_FAILED
SPEED = 10.                   # existing environment limit, m/s along any axis


def broken(states, nodes, dt=.01):
    """Accept a single replay or a batch. Leave trajectories untouched."""
    bad = np.zeros(states.shape[:-2], bool)
    # Bound scratch space even on long recordings with many elastic vertices.
    with np.errstate(invalid='ignore', over='ignore'):
        for track in (states, nodes):
            if track is None or not track.size:
                continue
            for start in range(0, len(track), 128):
                end = start+128
                a = track[start:end]
                bad[start:end] |= ~np.isfinite(a).all(axis=(-1, -2))
                p = a[..., :3]
                bad[start:end] |= (np.abs(p) > 100).any(axis=(-1, -2))
                if track is states:
                    bad[start:end] |= (np.abs(a[..., 7:10]) >= SPEED).any(axis=(-1, -2))
                j = max(start, 1)
                hop = np.abs(np.diff(track[j-1:end, ..., :3], axis=0))
                bad[j:end] |= (hop >= SPEED*dt).any(axis=(-1, -2))
    return bad
