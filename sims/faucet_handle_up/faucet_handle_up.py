"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/WEIRD/success/2023-12-20/Wed_Dec_20_21%3A18%3A24_2023/recordings/MP4/23804457.mp4 | 0–5.367 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Push the kitchen sink faucet handle upwards to turn the tap on.
Recording: DROID WEIRD+5a211037+2023-12-20-21h-18m-24s (CC-BY 4.0).

The arm starts above the stainless steel kitchen sink with jaws open (85 mm), closes its fingers (1 mm) by 4.3 s,
moves beneath the top-mounted chrome faucet lever, pushes the lever upwards/backwards by 17.5 degrees (10.5 to 18.5 s),
and pulls clear above the sink through 22.7 s.

Measured: both calibrated room cameras (23804457 and 28834630, <= 1 px fit on arm) triangulate the faucet base on the counter
([0.7243, 0.0240, 0.1667], 0.9 mm miss), lever pivot ([0.7333, 0.0329, 0.2728], 0.8 mm miss), start lever tip
([0.6590, 0.0354, 0.3460], 0.6 mm miss; r=104.3 mm), and end lever tip ([0.6849, 0.0362, 0.3653], 1.0 mm miss; r=104.4 mm),
giving 17.5 degrees of pure rotation about the horizontal +y hinge axis.
Physics: lever uses hinge(mass=0.12, width=0.104, kind='stiff') from engine/materials.py; bystander soap bottle uses loose('plastic', ...).
Guesses: lever valve friction (stiff hinge from materials.py), dish rack interior props, stove grates.
Not modeled: water stream, sponges behind faucet, small cups inside sink basin.
"""
from models.scenes.robot_views import arm, views
from engine.materials import hinge, loose

TOP = .1667
TAP = (.7243, .0240)
HAND = dict(arm(), hand=('robotiq_hand', dict(grip=.0, full=True, points=.005)))

scene = dict(
    title='Push the sink faucet handle upwards',
    task='faucet_handle_up',
    exposure=.55,
    arm=HAND,
    real={'counter/lever': 17.5},
    objects=[
        dict(name='counter', model=('wicker_counter', dict(has_faucet_joint=True)), at=[TAP[0], TAP[1], TOP],
             joints={'lever': hinge(mass=.12, width=.104, kind='stiff')}),
        dict(name='rack', model='wicker_dish_rack', at=[.560, .480, TOP + .0002]),
        dict(name='soap', model=('foam_can', dict(r=.030, height=.205, body=(.75, .80, .78), cap=(.12, .56, .24), top=.035)),
             at=[.665, -.255, TOP + .0002], **loose('plastic', .42)),
        dict(name='stand', model='robot_stand', at=[0, 0, 0]),
    ],
    views=views('faucet_handle_up'),
)


def success(r):
    q = r.angle('counter/lever')
    q0 = r.angle('counter/lever', 0)
    d_deg = q - q0
    return dict(
        lifted=10 < d_deg < 40,
        still=abs(q - r.angle('counter/lever', -min(30, len(r.states)))) < 1,
        soap_stays=r.tilt('soap') < 30,
        turned_deg=float(d_deg),
    )
