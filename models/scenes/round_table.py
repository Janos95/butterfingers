"""The room of DROID's REAL recordings 4f8ca688 with the round checked table. The arm stands level; the table was moved between the recordings.

    R = Room(middle=(x, y), top=z, turn=degrees, white=(x, y))       the table's middle and top, the direction of the checks and the middle of one white check, in the arm's frame
"""
import numpy as np

from models.scenes.robot_views import IRIS, arm, views


class Room:
    def __init__(self, middle, top, turn, white, r=.45, check=.04, **corner):
        self.middle, self.top, self.turn, self.corner, self.cloth = middle, top, turn, corner, dict(dict(r=r) if r != .45 else {}, **(dict(check=check) if check != .04 else {}))
        a, (dx, dy) = np.radians(turn), np.subtract(white, middle)
        self.white = tuple(round(float(v), 4) for v in (np.cos(a)*dx+np.sin(a)*dy, np.cos(a)*dy-np.sin(a)*dx))

    def at(self, x, y, z=0.):
        """x and y of the arm's frame, z above the table."""
        return [x, y, round(self.top+z, 5)]

    def scene(self, name, title, grip, things, room='white_corner', **more):
        around = [dict(name='table', model=('round_gingham_table', dict(white=self.white, **self.cloth)), at=[*self.middle, self.top], yaw=self.turn),
                dict(name='room', model=(room, self.corner) if self.corner else room, at=[0, 0, 0]), dict(name='stand', model='gingham_stand' if room == 'white_corner' else ('gingham_stand', dict(ground=-.90)), at=[0, 0, 0])]
        return dict(dict(title=title, task=name, exposure=1.3, arm=dict(arm(wrist=IRIS), hand=('robotiq_hand', dict(dict(grip=grip) if grip else {}, full=True))), objects=[*things, *around], views=views(name)), **more)
