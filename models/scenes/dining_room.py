"""The dining corner of DROID's TRI recordings of 29 January 2024, 13h37 to 14h26: one place of arm, table and both room cameras in three recordings."""
import numpy as np

TOP, YAW = -.0400, -31.45                                # height of the table top and turn of the room in the arm's frame
CORNER = (.644, .523)                                    # the table's corner at the wall, on the arm's side


def put(x, y, z=0., corner=CORNER, yaw=YAW, top=TOP):
    """A point of the room's frame (models/dining_corner.py) in the arm's."""
    c, s = np.cos(np.radians(yaw)), np.sin(np.radians(yaw))
    return [float(corner[0]+c*x-s*y), float(corner[1]+s*x+c*y), float(top+z)]


def room(corner=CORNER, yaw=YAW, top=TOP, **more):
    return [dict(name='room', model=('dining_room', more) if more else 'dining_room', at=put(0, 0, 0, corner, yaw, top), yaw=yaw), dict(name='stand', model=('robot_stand', dict(ground=round(top-.745, 4))), at=[0, 0, 0])]


def cloth(outline, mid, h=.055, seed=3, top=TOP):
    """The towel: its outline on the table and a point in it, in the arm's frame."""
    m = np.array(mid)
    return dict(name='towel', model=('heap_cloth', dict(outline=tuple(tuple(float(q) for q in np.round(np.array(p)-m, 4)) for p in outline), mid=(0., 0.), h=h, seed=seed)), at=[*mid, top+.0002])
