"""Source: https://huggingface.co/datasets/simple-world-lab/HiFi-UMI-2K/resolve/main/chunk-0349/part-0000/videos/observation.images.head_main/chunk-000/file-000.mp4#t=17576.36,17594.84 | 17576.36–17594.84 s | Licence: CC BY 4.0

Simple World Lab, HiFi-UMI-2K episode 813. Lift the blue lid, turn back
the partly open inner seal with the left hand, pinch a wipe and pull it out.
Estimates from the grippers: 19 x 10 cm packet, 9 cm lid, 6 cm mouth.
The compressed stack and plastic collar move together as a loose solid.
The crimped ends, label and top wipe bend. The label is already partly lifted
in the clip, so only its left seam is attached. Assume a 180 x 160 mm wipe
folded to four plies across, doubled back along its length. The transverse
folds stay together as a layered cloth. Mass, hinge drag, friction and
wet cloth properties estimated. The rest of the stack stays in the packet.
"""
import numpy as np

from engine.materials import SHEETS, layers
from engine.soft import grid
from tools.run import path


SHEETS['wet_nonwoven'] = dict(SHEETS['shirt'], weight=.205, half=.00032, core=.00005,
                               bend=(1.1e-6, 1.1e-6), mu=.52)
SHEETS['wipe_label'] = dict(SHEETS['film'], weight=.115, along=45000., across=45000.,
                            both=12000., shear=15000., bend=(1.2e-4, 1.2e-4), crease=65.)


def sheets():
    size = (.180, .040)
    p, _ = grid(size, .010)
    i = np.rint((p[:, 0]+.09)/.010).astype(int)
    x = np.where(i <= 12, i-6, 19-i)*.010
    z = np.where(i <= 12, .0194, .0254)
    x[i <= 12] += .004
    x[i >= 13] -= .004
    yield dict(name='wipe', stuff=layers('wet_nonwoven', 4), size=size, grid=.010,
               start=np.c_[x, p[:, 1], z], colour=(.96, .96, .93))

    size = (.042, .030)
    p, _ = grid(size, .007)
    yield dict(name='seal', stuff='wipe_label', size=size, grid=.007, at=(-.015, 0, .0302),
               stitches={'packet': np.flatnonzero(p[:, 0] < -.013)}, colour=(.10, .10, .48))
    for side in (-1, 1):
        size = (.018, .093)
        p, _ = grid(size, .016)
        yield dict(name='seam'+str(side), stuff='wipe_label', size=size, grid=.016,
                   at=(side*.086, 0, .014), stitches={'packet': np.flatnonzero(side*p[:, 0] < -.008)},
                   colour=(.65, .74, .88))


scene = dict(
    title='Flip up the blue lid, fold the inner blue flap to the left and pull the white wipe completely out. Hold it up clear of the open packet on the table.',
    task='pull_wipe', exposure=.65, hands=2,
    objects=[
        dict(name='packet', model='wipe_dispenser', at=[0, 0, .00005], mass=.226, friction=.48,
             joints={'lid': dict(mass=.012, friction=.005, damping=.00065, mu=.46)}),
        dict(name='desk', model='plywood_table', at=[0, .16, 0], yaw=90),
        dict(name='room', model='room', at=[0, 0, 0]),
    ],
    sheets=list(sheets()),
    views=[dict(eye=(.025, -.51, .39), target=(0, 0, .085), fov=46),
           dict(eye=(-.13, -.23, .46), target=(0, 0, .044), fov=39)],
)


def success(r):
    a = r.angle('packet/lid')
    w = r.sheet('wipe')
    rot, pos = r.frame('packet')
    low = w.p[:, 2].min()
    return dict(open_lid=a > 80, flap_back=((r.sheet('seal').edge('right')-pos) @ rot)[:, 0].mean() < -.029,
                out=low > .045, held=any(w.touches('jaw_left'+s) and w.touches('jaw_right'+s) for s in ('', '2')),
                upright=rot[2, 2] > .95 and abs(pos[2]) < .005,
                angle=a, low_mm=low*1000)

def demo():
    from scipy.spatial.transform import Rotation
    def pose(t, x, y, z, gap=0, tilt=0, yaw=90):
        return t, np.array([x, y, z])*.001, Rotation.from_euler('zx', [yaw, tilt], degrees=True).as_matrix(), gap*.001

    def tip(t, x, y, z, gap=0, tilt=0):
        return 5+t, np.array([x, y+6, z])*.001, Rotation.from_euler('y', tilt, degrees=True).as_matrix(), gap*.001

    right = [
        pose(0, 135, -125, 155, 32, 35),
        pose(.85, 0, -78, 60, 32, 35),
        pose(1.2, 0, -59, 49, 32, 35),
        pose(1.5, 0, -36, 48, 32, 35),
        pose(1.85, 0, -25, 73, 32, 30),
        pose(2.15, 0, -11, 93, 32, 23),
        pose(2.45, 0, 11, 111, 32, 14),
        pose(2.75, 0, 39, 119, 32, 0),
        pose(3.1, 0, 70, 115, 32, -10),
        pose(3.4, 0, 75, 150, 32),
        pose(3.65, 40, 20, 160, 32),

        tip(-.55, 202, -95, 125, 24),
        tip(1.5, 202, -95, 125, 24),
        tip(2.2, 3, 0, 70, 16, -3),
        tip(2.57, 3, 0, 26.8, 16, -3), tip(2.7, 3, 0, 26.8, 16, -3),
        tip(2.9, 1, 0, 26.8, 0, -3),
        tip(3.08, 1, 0, 26.8, 0, -3),
        tip(3.46, 1, 0, 93, 0), tip(4.2, 55, -40, 207, 0),
        tip(4.8, 135, -90, 242, 0), tip(5.3, 135, -90, 242, 0)]
    left = [
        tip(-5, -172, -109, 143, 60, 8), tip(-.95, -172, -109, 143, 60, 8),
        tip(-.35, -45, 0, 114, 60, 8),
        tip(0, -17, 0, 63, 60, 8), tip(.22, -17, 0, 37.5, 60, 8),
        tip(.35, -17, 0, 37.5, 60, 8), tip(.52, -32, 0, 37.5, 60, 8),
        tip(.73, -51, 0, 40, 60, 8), tip(.95, -70, 0, 47, 60, 6),
        tip(1.2, -91, 0, 42, 60), tip(1.5, -100, 0, 65, 60),
        tip(2, -201, -95, 140, 32), tip(5.3, -201, -95, 140, 32)]
    return np.concatenate([path(right), path(left)], axis=1)
