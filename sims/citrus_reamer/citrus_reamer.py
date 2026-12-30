"""Source: https://hd-epic.github.io/ (dataset) | 95.5–97.8 s | Licence: CC BY-NC 4.0

HD-EPIC P01-20240202-110250 at 95.5–97.8 s,
CC BY-NC 4.0, non-commercial only. The cook lifts the black reamer and
turns it clockwise to seat it again. Start just after lifting. The other
hand steadies the rim. At 318.1 s the removed reamer reveals the drive.

Scale from the hand and the rim (about 350 px across in the removal
view, assumed 188 mm). Hub ~90 px, drive end ~34 px, cone about two
fifths of rim diameter. Estimated 46 mm hub, 48 mm recess, 70 mm ribs.
STAND-IN: the black drive profile is partly obscured. Modelled as a
17 mm hexagon entering an 18 mm socket, with 14 mm engagement. The
exact shape, clearance, lift and turn are estimates. The assembled
processor is a single loose body. Masses and friction estimated.
The Franka path is ours. No motor operation or fruit in this step.
"""
import numpy as np
from engine.materials import loose

YAW = 21.
START = [.010,-.009,.249]

scene = dict(
    title='Turn the black citrus reamer onto the drive in the middle of the strainer until it sits all the way down, then let go.',
    task='citrus_reamer', holding=.070, clearance=.5, exposure=.8,
    objects=[
        dict(name='reamer',model='citrus_reamer',at=START,yaw=YAW,**loose('plastic',.058)),
        dict(name='processor',model='citrus_press',at=[0,0,.0001],**loose('plastic',2.9)),
        dict(name='counter',model=('table',dict(x0=-.45,x1=.45,y0=-.3,y1=.3)),at=[0,0,0]),
        dict(name='room',model=('work_hall',dict(back='red_brick',y1=.54)),at=[0,0,0])],
    views=[dict(eye=(.27,-.41,.53),target=(0,0,.202),fov=43),dict(wrist=1)])


def success(r):
    R,t = r.frame('reamer')
    B,p = r.frame('processor')
    x,y,z = (t-p) @ B
    return dict(seated=np.hypot(x,y)<.0015 and abs(z-.202)<.0015,
                level=R[:,2] @ B[:,2] > np.cos(np.radians(3)), upright=r.tilt('processor')<8,
                released=np.linalg.norm(r.points('reamer','hand'),axis=1).min()>.035,
                still=r.speed('reamer')<.02, height_mm=1000*(z-.202))
