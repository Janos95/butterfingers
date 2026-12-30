"""The bathroom vanity of the DROID recordings IRIS+226b9f35+2023-07-16-17h-26m to 41m: the counter's place in the arm's frame and what stands on it in all of them. The sims from it name only what is their own.

Measured with both room cameras, fitted anew (FINE) for 17h-41m-07s; the camera did not move between 17:26 and 17:42 (the counter's corners fall on the same picture points). The basin by its rim, its drain and what
stands in it (5 mm); the towel, the soap dish, the tubes and boxes by their outlines in both pictures (5 mm); the electric toothbrush and the jar by their outlines and the jaws.
Guessed: every weight; that the towel, the lying tubes, the boxes, the tap and the bottles do not move (all fixed); the mug's inside; the basin's floor between the points that something stands on.
Left out: a red toothbrush that stands in the mug, a plastic bag of cotton buds, a cable on the wall, the person in the door and what the mirror shows of the room beyond the arm.
"""
import numpy as np

from engine.compile import mat_quat, quat_mat                                                                              # noqa: F401
from models.scenes.robot_views import IRIS, arm, views
from engine.materials import loose

TOP, YAW = .0030, 184.8                                   # the stone's top; the vanity's x points back to the arm
O = np.array([.8747, .1399, TOP])                         # the foot of the splash behind the middle of the basin
R = np.array([[np.cos(np.radians(YAW)), -np.sin(np.radians(YAW)), 0], [np.sin(np.radians(YAW)), np.cos(np.radians(YAW)), 0], [0, 0, 1.]])


def at(x, y, z=0.):
    return (O+R@np.array([x, y, z])).tolist()


def leaning(x, y, z, yaw, up):
    """Place and turn of a thing that stands with its foot at x, y, z of the vanity, its top towards `up`."""
    up = np.array(up, float)/np.linalg.norm(up)
    a = np.array([np.cos(np.radians(yaw)), np.sin(np.radians(yaw)), 0]); a -= up*(a@up); a /= np.linalg.norm(a)
    return dict(at=at(x, y, z), quat=mat_quat(R@np.stack([a, np.cross(up, a), up], 1)).tolist())


def back(p):
    """Points of the world in the vanity's frame."""
    return (np.asarray(p)-O)@R


JAR, BRUSH, MUG = loose('plastic', .075), loose('plastic', .13), loose('plastic', .16)


def lying(flat, cap):
    """A small tube that lies on the stone: the middle of its flat end and the end of its cap, x and y of the vanity."""
    f, c = np.array(flat, float), np.array(cap, float); d = (c-f)/np.linalg.norm(c-f); o = (f+c)/2+.004*d
    return dict(at=at(*o, .0004), yaw=YAW+float(np.degrees(np.arctan2(d[1], d[0]))))


def cap_down(foot, up, wide):
    """A small tube that stands on its cap: the cap's end, the way up to the flat end, and the direction (degrees) its flat end is wide in."""
    up = np.array(up, float)/np.linalg.norm(up)
    y = np.array([np.cos(np.radians(wide)), np.sin(np.radians(wide)), 0]); y -= up*(y@up); y /= np.linalg.norm(y)
    o = np.array(foot, float)+.050*up; z = np.cross(-up, y); o -= .010*z
    return dict(at=at(*o), quat=mat_quat(R@np.stack([-up, y, z], 1)).tolist())


def in_mug(r, name):
    """Is the thing in the mug: does its lowest end lie on the mug's floor, and does the mug still stand?"""
    p = r.points(name, 'mug'); low = p[p[:, 2] < p[:, 2].min()+.006]
    return bool(.004 < p[:, 2].min() < .020 and np.hypot(low[:, 0], low[:, 1]).max() < .040 and r.tilt('mug') < 6)


def bath(title, task, grip, jar, brush, mug, floss=(.314, .296), things={}, more=(), jar_fixed=False):
    """The whole scene; jar, brush and mug: where they are; things: what bath_things_b is given; more: further objects; jar_fixed: the jar cannot move."""
    return dict(
        title=title, task=task, exposure=0., arm=dict(arm(wrist=IRIS), hand=('robotiq_hand', dict(grip=grip, full=True, points=.005))),
        objects=[
            dict(name='room', model='bath_vanity', at=at(0, 0), yaw=YAW),
            *([dict(name='jar', model='vaseline', **jar, **({} if jar_fixed else JAR))] if jar else []),
            dict(dict(name='brush', model='electric_brush', **BRUSH), **brush),
            dict(name='mug', model='cutlery_green_cup', **mug, **MUG),
            dict(name='floss', model=('small_floss_box', dict(sx=.042, sy=.037, sz=.018)), at=at(*floss, .0080), yaw=YAW+65),
            *more,
            dict(name='things', model=('bath_things_b', things) if things else 'bath_things_b', at=at(0, 0), yaw=YAW),
            dict(name='toilet', model='plain_toilet', at=at(1.68, 1.28, -.770), yaw=YAW),
            dict(name='chair', model='office_chair', at=at(.85, 3.25, -.768), yaw=YAW+160),
            dict(name='stand', model=('black_low_stand', dict(ground=-.767)), at=[0, 0, 0]),
        ],
        views=views(task),
    )


def stands(x, y, yaw):
    return dict(at=at(x, y, .0003), yaw=YAW+yaw)
