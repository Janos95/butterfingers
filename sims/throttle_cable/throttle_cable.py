"""Source: https://archive.org/details/youtube-Bm8P_ZxscXU?start=266 | 266–310 s | Licence: CC BY 3.0

Aaron Greenway, How To Fix A Sticky Throttle On A Dirt Bike. Scale estimated
from a 22 mm handlebar. The slot profile, exposed wire, clearances, masses
and stiffness are estimates. The short wire flexes between the adjuster and
the loose brass nipple. The elbow and stub of outer sheath are rigid. Only
the right end of the handlebar is modelled, without the return spring. The
clip ends with both halves held together, before the clamp bolts go in.
"""
import numpy as np
from scipy.spatial.transform import Rotation
from engine.materials import loose
from engine.success import surface
from tools.run import path


def xyz(x, y, z):
    """Millimetres from the stop collar in world axes, in metres."""
    return np.array([x, y+140, z+160])*.001


def rot(axis, degrees):
    return Rotation.from_euler(axis, degrees, degrees=True)


along = rot('x', -90).as_quat()
rest = rot('x', -96.28)
scene = dict(
    title=('Slide the black grip onto the silver handlebar, with the pale stripe facing the cable. '
           'Feed the brass cable end into the slot in the cream cam. Twist the grip about 30 degrees '
           'counterclockwise looking from its free end to hook the cable. Hold the two black housing '
           'halves closed around the cam, one in each hand.'),
    task='throttle_cable', hands=2, exposure=.95,
    objects=[
        dict(name='bar', model='throttle_bar', at=xyz(0, 0, 0), quat=along),
        dict(name='grip', model='throttle_grip', at=xyz(105, 156, -127.34), quat=rest.as_quat(), **loose('rubber', .109)),
        dict(name='elbow', model='throttle_elbow', at=xyz(-178, 0, -123.95), quat=along, **loose('metal', .076)),
        dict(name='barrel', model='cable_nipple', at=xyz(-197.5, 14.5, -123.95), quat=along, **loose('metal', .0034)),
        dict(name='cover', model='throttle_cover', at=xyz(125, 0, -123.95), quat=along, **loose('metal', .046)),
        dict(name='table', model='table', at=[0, 0, 0]),
        dict(name='room', model='room', at=[0, 0, 0])],
    cables=[dict(name='wire', radius=.00085, density=.012, EI=.00012, step=.0045,
                 friction=.3, rgb=(.65, .66, .68), points=[xyz(-205, 14.5, -123.95).tolist()],
                 start=dict(to='elbow', at=[-.0315, 0, .0145], dir=[1, 0, 0]),
                 end=dict(to='barrel', at=[-.003, 0, 0], dir=[-1, 0, 0]))],
    views=[dict(eye=(-.08, -.21, .77), target=(-.03, .235, .09), fov=44)])


def demo():
    right, left = [], []

    def move(hand, t, x, y, z, gap, lean=0, yaw=0, pitch=0):
        wrist = rot('x', pitch)*rot('y', lean)*rot('z', yaw)
        hand.append((t, xyz(x, y, z), wrist.as_matrix(), gap*.001))

    # The grip lies slightly downhill from its wide flange to its end cap.
    move(right, 0, 105, 277.3, -25, 56, pitch=-6.28)
    move(right, .8, 105, 277.3, -140.7, 56, pitch=-6.28)
    move(right, 1.1, 105, 277.3, -140.7, 29, pitch=-6.28)
    move(right, 1.35, 105, 277.3, -140.7, 29, pitch=-6.28)
    move(right, 2.45, 105, 277, 0, 29)
    move(right, 3.3, 0, 277, 0, 29)
    move(right, 4.65, 0, 130.5, 0, 29)
    move(right, 6, 0, 130.5, 0, 29)
    move(right, 6.85, 0, 130.5, 0, 29, 31)
    move(right, 7.15, 0, 130.5, 0, 54, 31)
    move(right, 7.85, 54, 130.5, 90, 54, 31)

    # Keep the elbow in the left hand while twisting the cam around the nipple.
    move(left, 0, -226, 13, -12, 46, -44, 90)
    move(left, 2.8, -226, 13, -12, 46, -44, 90)
    move(left, 3.55, -226, 13, -124, 46, -44, 90)
    move(left, 3.85, -226, 13, -124, 22, -44, 90)
    move(left, 4.1, -226, 13, -124, 22, -44, 90)
    move(left, 5, -226, 13, 0, 22, -44, 90)
    move(left, 5.95, -48, 13, 0, 22, -44, 90)
    move(left, 12.65, -48, 13, 0, 22, -44, 90)

    # Change from the grip to the separate cover, then close the seam.
    move(right, 8.85, 164, 13, -25, 46, 28, -90)
    move(right, 9.55, 164, 13, -124, 46, 28, -90)
    move(right, 9.85, 164, 13, -124, 22, 28, -90)
    move(right, 10.1, 164, 13, -124, 22, 28, -90)
    move(right, 10.9, 164, 13, 0, 22, 28, -90)
    move(right, 11.75, 39, 13, 0, 22, 28, -90)
    move(right, 12.65, 39, 13, 0, 22, 28, -90)
    return np.concatenate([path(right), path(left)], axis=1)


def success(r):
    def tilt(name):
        return np.degrees(np.arccos(np.clip(r.frame(name)[0][1, 2], -1, 1)))

    def holding(hand, part):
        gap = r.states[-1, r.index(hand), 13]
        # Test the two pads against the surface, including flat faces that
        # can span the entire pad without a vertex inside it.
        i = r.index(part)
        skin = r.e.__dict__.setdefault('skin', {})
        if i not in skin:
            skin[i] = surface(r.e, i)
        R, t = r.frame(part)
        p = r.local(skin[i] @ R.T + t, hand)
        pads = p[(abs(p[:, 1]) < .009) & (p[:, 2] > -.009) & (p[:, 2] < .035)]
        return .0015 < gap < .0799 and all(np.any(abs(pads[:, 0]-s*gap/2) < .002) for s in (-1, 1))

    # Both ends of the brass cylinder need to be in the curved part of the slot.
    b, t = r.frame('barrel')
    pin = r.local(t + np.outer([-.0045, .0045], b[:, 2]), 'grip')
    radius = np.linalg.norm(pin[:, :2], axis=1)
    angle = np.degrees(np.arctan2(pin[:, 1], -pin[:, 0]))
    axis = r.local(xyz(0, 8, 0), 'grip')

    # The unbolted housing can turn as a unit on the round bar. Check both
    # shell centres against the shaft and the two pairs of lugs against each other.
    ends = np.array([[0, -.031, .013], [0, .031, .013]])

    halves = [r.frame(name) for name in ('elbow', 'cover')]
    left, right = [ends @ R.T + p for R, p in halves]
    seam = np.linalg.norm(left-right, axis=1)
    offset = max(np.linalg.norm(p-xyz(0, 0, 0)) for _, p in halves)
    return dict(seated=np.linalg.norm(axis) < .0025 and tilt('grip') < 1.5,
                hooked=np.all((abs(radius-.0195) < .002) & (angle > 22) & (angle < 38))
                       and abs(pin[:, 2].mean()-.0065) < .0016 and tilt('barrel') < 12,
                closed=seam.max() < .003 and offset < .003,
                still=max(r.speed(n) for n in ('elbow', 'cover', 'grip', 'barrel')) < .01,
                held=any(holding('hand', a) and holding('hand2', b) for a, b in [('cover', 'elbow'), ('elbow', 'cover')]),
                angle_deg=angle.mean(), seam_mm=seam.max()*1000)
