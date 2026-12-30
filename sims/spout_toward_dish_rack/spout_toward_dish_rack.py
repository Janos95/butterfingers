"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/IRIS/success/2023-05-26/Fri_May_26_11%3A06%3A47_2023/recordings/MP4/23404442.mp4 | 0–1.983 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

DROID IRIS+7dfa2da3+2023-05-26-11h-06m-47s, CC BY 4.0.

The jaws close beside the tap at 5 s. The closed hand pushes it round
from 5.5 to 7.5 s, then rises. Base (.957,-.309,-.018) and nozzle centre
(.741,-.411,.107) to (.756,-.166,.129) by stereo, giving 61 degrees.
Counter direction from the sink edge. Mass, limits beyond the stroke,
and dish rack contents estimated. Drawer travel limited by the stand.
Franka mounted at (+40,-85) mm on the plate, yaw -45 degrees to keep
the far end of the stroke reachable from randomized starts.
"""
from models.scenes.robot_views import IRIS, arm, views
from engine.materials import hinge, loose, slide


scene = dict(
    title='Push the metal tap spout across the sink towards the white dish rack, by at least 50 degrees',
    task='spout_toward_dish_rack', exposure=-.45,
    arm=dict(arm(wrist=IRIS), hand=('robotiq_hand', dict(grip=.001, full=True, points=.005))),
    real={'kitchen/tap': 61.},
    objects=[
        dict(name='kitchen', model='cistern_sink', at=[.957, -.309, -.018], yaw=-87.56,
             joints={'tap': hinge(.35, .247, 'stiff', angle=23.),
                     'drawer': slide(2.5, 'runner', limits=[0., .211])}),
        dict(name='tongs', model='valve_tongs', at=[.476, .368, -.0177], yaw=74., **loose('plastic', .065)),
        dict(name='stand', model='lab_stand', at=[0, 0, 0]),
    ], views=views('spout_toward_dish_rack'))


def success(r):
    q = r.angle('kitchen/tap')
    turn = r.angle('kitchen/tap', 0) - q
    return dict(toward_rack=q < -26. and turn > 49.,
                still=abs(q - r.angle('kitchen/tap', -min(30, len(r.states)))) < 1.5,
                turn_deg=turn)
