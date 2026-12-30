"""Convert scene views and wrist lenses to CUDA cameras."""
import numpy as np

from .bindings import Camera, F
from .mesh_geometry import mat_quat


def look_at(eye, target, up=(0, 0, 1)):
    """Camera pose with x right, y down, z forward."""
    z = np.subtract(target, eye).astype(float)
    z /= np.linalg.norm(z)
    x = np.cross(z, up)
    x /= np.linalg.norm(x)
    return [*eye, *mat_quat(np.stack([x, np.cross(z, x), z], 1))]


# Wrist cameras, fixed to the hand: pose, focal length and radius of the picture at a width of 640. The YAM's sees 195 degrees, equidistant.
# The Franka's is an ordinary lens 5 cm beside the hand, 75 degrees in a square picture (radius 0: no fisheye).
YAM = [0, .05930478, .06828868, .95371695, 0, 0, .30070580], 640/np.deg2rad(195), 320.
GLOVE = [.001, .039, .110, .99167, 0, 0, -.12880], 168., 345.
PANDA = [0, .05, .1034, 1, 0, 0, 0], 320/np.tan(np.radians(37.5)), 0.


def camera(d, size, hands, lens=YAM):
    w, h = size
    if d.get('fish'):                                    # a wide lens in the room: focal length in pixels at a width of 640
        f = d['fish']*w/640
        return Camera((F*7)(*(d.get('pose') or look_at(d['eye'], d['target'], d.get('up', (0, 0, 1))))), f, f, w/2, h/2, w, 0, 1, d.get('env', 0))
    if d.get('wrist'):
        pose, f, circle = lens[0], lens[1]*w/640, lens[2]*w/640
        return Camera((F*7)(*pose), f, f, w/2, h/2, circle, hands[d['wrist']-1], int(circle > 0), d.get('env', 0))
    f = d['fov_px']*w/d.get('width', w)
    x, y = (o*w/d.get('width', w) for o in d.get('off', (0, 0)))          # a real camera's middle is some pixels off
    return Camera((F*7)(*(d.get('pose') or look_at(d['eye'], d['target']))), f, f, w/2+x, h/2+y, 0, 0, 0, d.get('env', 0))
