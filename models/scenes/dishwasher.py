"""The dishwasher in the white kitchen of DROID's IPRL recordings edf28ef3, 20 December 2023 (13h-15m to 13h-21m): the cart with the arm and both room cameras stands before its open door.

    scene(NAME, TITLE, slide(...))       the frame: the counter's front top corner at the side wall, x out of the dishwasher, y towards the wall, z up"""
import numpy as np

from engine.compile import mat_quat
from models.scenes.robot_views import IRIS, arm, base, views

CORNER, TURN = (1.0055, .152, .158), -105.87             # corner in the arm's frame and turn, clicked in both cameras of 13h-15m-30s and 13h-20m-41s


def scene(name, title, rack, exposure=1.6, **more):
    lean = base(name)[0]
    o = [round(float(v), 4) for v in lean @ np.array(CORNER)]
    return dict(title=title, task=name, exposure=exposure, arm=dict(arm(wrist=IRIS), hand=('robotiq_hand', dict(full=True))), views=views(name), objects=[
        dict(name='dishwasher', model='dishwasher', at=o, yaw=TURN, joints={'rack': rack}), dict(name='nook', model='round_nook', at=o, yaw=TURN),
        dict(name='stand', model=('robot_stand', dict(x0=-.42, ground=round(o[2]-.900+.006, 3))), at=[0, 0, 0], quat=mat_quat(lean).tolist())], **more)
