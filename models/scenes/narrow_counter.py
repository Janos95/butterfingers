"""The narrow kitchen of DROID's TRI recordings of 8 February 2024, 13h-48m to 15h-00m. Arm, stand and both room cameras stand on one cart, which was not moved between them: one place for all."""
import numpy as np

from engine.compile import mat_quat
from models.scenes.robot_views import arm, base, views

ORIGIN, TURN = np.array([.590, .335, .143]), 180.33      # the counter's front corner beside the door, and the way out of the drawers, in the arm's frame


class Narrow:
    def __init__(self, name):
        self.name, self.lean = name, base(name)[0]
        self.origin = self.lean @ ORIGIN
        c, s = np.cos(np.radians(TURN)), np.sin(np.radians(TURN))
        self.R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.]])

    def at(self, x, y, z=0.):
        """A place in the kitchen: x out of the drawers, y along the counter towards the sink, z above it."""
        return (self.origin+self.R @ [x, y, z]).tolist()

    def lie(self, a, b, roll=0.):
        """Place of a long thing (its end at 0, its length along +x) from a towards b, both in the kitchen's frame."""
        a, b = np.array(self.at(*a)), np.array(self.at(*b))
        x = (b-a)/np.linalg.norm(b-a)
        y = np.cross([0, 0, 1], x)
        y /= np.linalg.norm(y)
        z, c, s = np.cross(x, y), np.cos(np.radians(roll)), np.sin(np.radians(roll))
        return dict(at=a.tolist(), quat=mat_quat(np.stack([x, c*y+s*z, c*z-s*y], 1)).tolist())

    def scene(self, title, things, grip, exposure=2.3, unit={}, counter={}, room={}, fixed=(), **more):
        """unit, counter, room: arguments of dishwasher_drawers, narrow_things and narrow_room."""
        o = self.at(0, 0)
        rest = [dict(name=n, model=(m, a) if a else m, at=o, yaw=TURN) for n, m, a in (('unit', 'dishwasher_drawers', unit), ('counter', 'narrow_things', counter), ('room', 'narrow_room', room))]
        rest.append(dict(name='stand', model=('robot_stand', dict(x0=-.42, x1=.150, half=.262, ground=round(-.893+float(self.origin[2]), 3))), at=[0, 0, 0], quat=mat_quat(self.lean).tolist()))
        return dict(title=title, task=self.name, exposure=exposure, arm=dict(arm(), hand=('robotiq_hand', dict(grip=grip, full=True, points=.005))), objects=[*things, *rest, *fixed], views=views(self.name), **more)

    def seen(self, r, body, i=-1):
        """Points of a body in the kitchen's frame."""
        return (r.points(body, i=i)-self.origin) @ self.R

    def in_first(self, r, body, out=.324, high=-.045):
        """Wholly between the boards of the top drawer, that stands `out` open, and not sticking out of it."""
        x, y, z = self.seen(r, body).T
        return x.min() > -.4 and x.max() < out-.048 and y.min() > .065 and y.max() < .325 and z.min() > -.187 and z.max() < high

    def in_drawer(self, r, body, high=-.205):
        """Wholly between the boards of the open drawer and not sticking out of it."""
        x, y, z = self.seen(r, body).T
        return x.min() > -.110 and x.max() < .378 and y.min() > .066 and y.max() < .324 and z.min() > -.310 and z.max() < high


def clear(r, body):
    """From the hand to the nearest point of a body, m."""
    return np.linalg.norm(r.points(body)-r.frame('hand')[1], axis=1).min()
