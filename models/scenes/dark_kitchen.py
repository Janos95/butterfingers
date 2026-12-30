"""The dark kitchen of DROID's IPRL recordings 41a1536a (October and November 2023). The arm and both room cameras stand on one cart that was moved about in it.

    K = Kitchen('NAME', (x, y), top, turn)       the kitchen's origin (library/dark_kitchen.py), the counter's height and the direction of its wall, all in the arm's frame
    K.at(x, y, z), yaw=K.turn+...                a place in the kitchen's frame, z above the counter
"""
import numpy as np

from models.scenes.robot_views import IRIS, arm, views


class Kitchen:
    def __init__(self, name, origin, top, turn, **room):
        self.name, self.origin, self.top, self.turn, self.room = name, origin, top, turn, room
        self.c, self.s = np.cos(np.radians(turn)), np.sin(np.radians(turn))

    def at(self, x, y, z=0.):
        return [round(float(v), 5) for v in (self.origin[0]+self.c*x-self.s*y, self.origin[1]+self.s*x+self.c*y, self.top+z)]

    def local(self, p):
        """Points of the world in the kitchen's frame."""
        d = np.asarray(p)-[*self.origin, self.top]
        return np.stack([self.c*d[..., 0]+self.s*d[..., 1], -self.s*d[..., 0]+self.c*d[..., 1], d[..., 2]], -1)

    def scene(self, title, grip, things, exposure=1., pads=None, **more):
        """pads: distance of the mesh points on the hand's pads, for smooth things."""
        o, model = self.at(0, 0), ('dark_room', self.room) if self.room else 'dark_room'
        room = [dict(name='kitchen', model=model, at=o, yaw=self.turn), dict(name='stove', model='black_range', at=o, yaw=self.turn),
                dict(name='stand', model=('robot_stand', dict(ground=round(self.top-.909, 4))), at=[0, 0, 0])]
        return dict(title=title, task=self.name, exposure=exposure, arm=dict(arm(wrist=IRIS), hand=('robotiq_hand', dict(grip=grip, full=True, **(dict(points=pads) if pads else {})))), objects=[*things, *room], views=views(self.name), **more)
