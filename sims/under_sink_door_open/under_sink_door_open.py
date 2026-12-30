"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/IRIS/success/2023-06-05/Mon_Jun__5_15%3A32%3A51_2023/recordings/MP4/23404442.mp4 | 0–4.3 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

DROID IRIS+7dfa2da3+2023-06-05-15h-32m-51s, CC BY 4.0.
Grip 11.1–14 s. Circle fit to 11.3–13.7 s gives centre (.434,-.810),
radius .440 m, residual .27 mm. Handle ends from room 1 frame 4 and
wrist 95/154, spacing about .106 m. Final top edge in room 1 frame 254
suggests about 60 degrees including coast. Estimate mass, interior,
counter depth and tap. Both leaves stop against the neighbouring units.
The Franka grasps 4 cm lower, follows the full arc from a pedestal and
releases. Direct retargeting exceeded 1 mm overlap. The recorded hand
contacts the leaf again on departure (23 mm peak tracking error).
Ceiling panels and room beyond the camera are estimates.
"""
from models.scenes.robot_views import arm, views
from engine.materials import hinge

scene = dict(
    title='Open the right cabinet door under the sink at least 48 degrees',
    task='under_sink_door_open', exposure=.3,
    arm=dict(arm(), hand=('robotiq_hand', dict(grip=.014, full=True, points=.005))),
    real={'sink/right_door': 60},
    objects=[
        dict(name='sink', model='basin_sink', at=[.4342,-.8101,0], yaw=10.,
             joints={name: hinge(5., .489) for name in ('right_door','left_door')}),
        dict(name='stand', model='robot_stand', at=[0,0,0]),
    ],
    views=views('under_sink_door_open'),
)


def success(r):
    q = r.angle('sink/right_door')
    return dict(open=q > 48, other_closed=abs(r.angle('sink/left_door')) < 4,
                still=abs(q-r.angle('sink/right_door', -min(30,len(r.states)))) < 1,
                opened_deg=q)
