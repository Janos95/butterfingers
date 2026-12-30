"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/IRIS/success/2023-06-12/Mon_Jun_12_15%3A51%3A19_2023/recordings/MP4/23404442.mp4 | 0–2.417 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

DROID IRIS+7dfa2da3+2023-06-12-15h-51m-19s, CC BY 4.0.

Closed pads sweep the open door toward its frame at 5.5 to 9 s.
The counter edge and bar set the front direction. Triangulating the upper
corners with camera 1 and wrist frame 79 gives an outer edge at z=.034 from (.70,.57) to
(.293,.700). The stop at 90 degrees keeps the panel parallel to the partition.
Hinge depth, door mass, appliances and room estimated.
Outside view uses a longer camera distance of 1.72 m to include the waiting hand.
Franka trails the command up to 29 mm at 6.7 s as the panel swings.
"""
from models.scenes.robot_views import IRIS, arm, views
from engine.materials import hinge, loose

NAME = 'steel_sink_door_close'
scene = dict(
    title='Close the open wooden cabinet door under the steel sink',
    task=NAME, exposure=.65, real={'kitchen/door': 87},
    arm=dict(arm(wrist=IRIS), hand=('robotiq_hand', dict(grip=.001, full=True, points=.005))),
    objects=[
        dict(name='kitchen', model='steel_sink', at=[.695,.564,.071], yaw=-110.7,
             joints={'door': hinge(4.1, .425, angle=87.)}),
        dict(name='bottle', model=('water_bottle', dict(r=.044, height=.254, rgb=(.94,.94,.94),
             label=(.62,.10,.08))), at=[.412,-.414,.0713], **loose('metal', .41)),
        dict(name='stand', model=('robot_stand', dict(ground=-.829)), at=[0,0,0]),
    ], views=views(NAME))


def success(r):
    q = r.angle('kitchen/door')
    return dict(shut=abs(q) < 4, still=r.speed('kitchen/door', last=.3) < .04,
                upright=r.tilt('bottle') < 15, left_open_deg=q)
