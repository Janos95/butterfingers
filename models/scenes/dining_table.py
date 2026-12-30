"""The dining table of DROID's IPRL recordings edf28ef3 of 1 January 2024: one place, eight recordings. The arm and both room cameras stand on one cart that was moved about.

    T = Table('NAME', middle=(x, y), top=z, turn=degrees)       the table's middle and top and the direction of the window wall, in the arm's frame
"""
from models.scenes.robot_views import IRIS, arm, views


class Table:
    def __init__(self, name, middle, top, turn, chairs=None, **room):
        self.name, self.middle, self.top, self.turn, self.chairs, self.room = name, middle, top, turn, chairs, room

    def at(self, x, y, z=0.):
        """x and y of the arm's frame, z above the table."""
        return [x, y, self.top+z]

    def scene(self, title, grip, things, exposure=None, **more):
        t = [*self.middle, self.top]
        room = [dict(name='table', model='dining_table', at=t, yaw=self.turn), dict(name='chairs', model=('chairs', dict(places=self.chairs)) if self.chairs else 'chairs', at=t, yaw=self.turn),
                dict(name='room', model=('wide_room', self.room) if self.room else 'wide_room', at=t, yaw=self.turn), dict(name='stand', model=('robot_stand', dict(ground=round(self.top-.76, 4))), at=[0, 0, 0])]
        return dict(title=title, task=self.name, exposure=exposure or (1.2 if 'day' in self.room else 2.4), arm=dict(arm(wrist=IRIS), hand=('robotiq_hand', dict(grip=grip, full=True))), objects=[*things, *room], views=views(self.name), **more)
