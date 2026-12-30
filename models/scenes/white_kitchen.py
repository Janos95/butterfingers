"""The white kitchen of DROID's IPRL recordings edf28ef3 (18 and 20 December 2023): one room, the arm and both room cameras stand on one cart that was moved about.

    k = Kitchen('NAME', origin=(x, y, z), turn=degrees)       the near front top corner of the drawer unit, measured in the arm's frame; turn: direction out of the drawers
"""
import numpy as np

from engine.compile import mat_quat
from models.scenes.robot_views import IRIS, arm, base, views


class Kitchen:
    def __init__(self, name, origin, turn, **room):
        self.name, self.lean, self.turn, self.room = name, base(name)[0], turn, room
        self.origin = self.lean @ origin
        c, s = np.cos(np.radians(turn)), np.sin(np.radians(turn))
        self.R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.]])

    def at(self, x, y, z=0.):
        """A place in the kitchen: x out of the drawers, y along the front away from the stove, z above the marble."""
        return (self.origin+self.R @ [x, y, z]).tolist()

    def scene(self, title, things, grip=None, exposure=2.3, drawer=None, fixed=(), **more):
        """drawer: its joint, else it is shut and part of the unit. fixed: more furniture. Without `grip` nothing is held."""
        o, hand = self.at(0, 0), dict(full=True, **({'grip': grip} if grip is not None else {}))
        room = [dict(name='unit', at=o, yaw=self.turn, **(dict(model='white_drawers', joints={'drawer': drawer}) if drawer else dict(model=('white_drawers', dict(slides=False))))),
                dict(name='room', model=('round_room', self.room) if self.room else 'round_room', at=o, yaw=self.turn),
                dict(name='stand', model=('robot_stand', dict(x0=-.42, ground=round(-.884+float(self.origin[2]), 3))), at=[0, 0, 0], quat=mat_quat(self.lean).tolist())]
        return dict(title=title, task=self.name, exposure=exposure, arm=dict(arm(wrist=IRIS), hand=('robotiq_hand', hand)), objects=[*things, *room, *fixed], views=views(self.name), **more)
