"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/PennPAL/success/2023-07-14/Fri_Jul_14_17%3A29%3A48_2023/recordings/MP4/25455306.mp4 | 0–3.25 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Swing the spout of the tap from the right to the left side of the basin. Recording: DROID PennPAL+acda9df3+2023-07-14-17h-29m-48s (a person teleoperates a Franka, CC-BY 4.0).

The arm takes the recorded joint angles; its jaws stay open. A finger comes down at the right of the spout (4.6 to 5.5 s) and pushes it over the basin until 9.1 s, then the hand
leaves. The sink is one of a mock kitchen in a lab, in the room of the recording; its block, basin, tap and spout were clicked in both room cameras. Spout and lever turn on stiff
hinges of engine.materials (they stay where they are left); how hard the real ones turn is a guess. No water runs, in reality neither. In the replay the finger that leaves drags
the spout back from 56 to 72 degrees; the real one stays at 59, so the end is 13 degrees off. The rule asks for less than 80 (start 175).
"""
from models.scenes.robot_views import arm, views
from engine.materials import MU, hinge

scene = dict(
    title='Swing the spout of the tap over the sink to the left side', task='spout_swing', exposure=-.35, arm=arm(),
    objects=[
        dict(name='sink', model='lab_sink', at=[.792, .1065, .100], yaw=-3.3, joints={'lever': dict(hinge(.15, .12, 'stiff'), angle=0.), 'spout': dict(hinge(.25, .2, 'stiff'), angle=175.)}),
        dict(name='bottle', model=('blue_label_bottle', dict(r=.0375, height=.262)), at=[.833, .355, .1003], yaw=200, mass=.95, friction=MU['plastic']),
        dict(name='stand', model='robot_stand', at=[0, 0, 0]),
    ],
    views=views('spout_swing'), real={'sink/spout': 116.},
)


def success(r):
    q = r.angle('sink/spout')
    return dict(at_the_left=19 < q < 80, still=r.speed('sink/spout', last=.5) < .01, others_stand=r.tilt('bottle') < 30, turned_deg=r.angle('sink/spout', 0)-q)
