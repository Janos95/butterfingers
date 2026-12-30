"""Signed turns around world Z for upright objects."""
import numpy as np


def degrees(r, name):
    """Follow the body's x axis across the ±180 degree boundary."""
    q = r.states[:, r.index(name), 3:7].astype(float)
    x, y, z, w = q.T
    yaw = np.unwrap(np.arctan2(2*(x*y+w*z), w*w+x*x-y*y-z*z))
    return np.degrees(yaw[-1]-yaw[0])
