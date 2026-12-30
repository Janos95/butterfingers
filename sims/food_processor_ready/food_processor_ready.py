"""Source: https://epic-kitchens.github.io/2024 (dataset) | 15:14–16:01 | Licence: CC BY-NC 4.0

EPIC-KITCHENS-100 P02_129, 15:14-16:01 (CC BY-NC 4.0, NON-COMMERCIAL). A chain: biscuits into the bowl of a food processor, the lid on and locked, the round cap over the second drive on and locked.
In the film the person puts biscuits in, locks the lid, presses the button, and nothing runs; they lock the lid again and again until they see that the round cap is not locked. They take it off, look at the lugs inside it, put it back and turn it, and the machine runs.
Measured in the frames of P02_129_434 against the block (190 mm across, common size): step 127 mm across the cap's foot, a rim with three unequal notches, in the cap a long lug, a middle one and a small white tab; bowl about 178 across, tube 64 long. Guessed: heights (step 14 mm, cap 62, bowl 122), 2.5 degrees of play beside the lugs, turns of 22 and 25 degrees, the lugs of the lid (seen from outside only).
Changed: the cap's upper part is 77 mm across instead of about 95, so that the jaws reach around it. Three biscuits lie on the worktop, in the film they come out of a packet. Bowl and block are one solid piece. Without blades or working switches. The back of the casing, feet, cord routing and kitchen dimensions are inferred from P02_129 clips 428, 434 and 438.
Hidden: the cap's lugs are inside it and only one turn of 360 degrees lets them in; anywhere else it lies 9 mm too high, and before it is turned to the stop it sits down but comes off again. The same holds for the lid; a biscuit that stands up against the shaft keeps it from going down.
Checks: path of 43 s; Franka 3 of 3 and with six rests of 10 s; still fails, 25 mm off from the lid on fails 5 of 5, cap or lid 5 degrees off or not turned fails; no lost contacts; 1.7 times real time."""
import numpy as np

# as in models/processor_lid.py
DECK, CY, TURN, BOWL, RIM, LID_TURN = .104, .016, 22., (.194, .006), .122, 25.
AT = [-.07, .13, .0002]
scene = dict(
    title='Put all three biscuits into the clear bowl, then lock the domed lid on the bowl and the round grey cap on the round step of the motor block: both lie flat all round, are turned clockwise (seen from above) as far as they go, and are let go',
    task='food_processor_ready', exposure=.7,
    objects=[dict(name='cap', model='drive_cap', at=[-.235, -.075, .0002], yaw=150, mass=.12, friction=.35, roll=.0005),
             dict(name='lid', model='bowl_lid', at=[.295, -.135, .0132], yaw=125, mass=.19, friction=.3, roll=.0005),
             *[dict(name=f'biscuit_{k}', model='biscuit', at=[x, y, .0002], yaw=20*k, mass=.012, friction=.5, roll=.0005) for k, (x, y) in enumerate([(-.075, -.155), (.02, -.115), (.115, -.165)])],
             dict(name='processor', model='food_processor', at=AT),
             dict(name='counter', model='processor_counter', at=[0, 0, 0]),
             dict(name='room', model='processor_room', at=[0, 0, -.88])],
    views=[dict(eye=(.03, -.62, .60), target=(.03, .01, .05), fov=52), dict(eye=(-.42, -.40, .42), target=(.02, .03, .07), fov=50)])


def turned(R):
    return float(np.degrees(np.arctan2(R[1, 0], R[0, 0])))              # 0 locked


def success(r):
    out, num = {}, {}
    for name, at in (('cap', [0, CY, DECK]), ('lid', [*BOWL, RIM])):
        R, p = r.frame(name)
        d, a = p-np.array(AT)-at, turned(R)
        out.update({name+'_down': abs(d[2]) < .001 and r.tilt(name) < .8 and np.hypot(d[0], d[1]) < .004, name+'_locked': -6 < a < 8})
        num.update({name+'_deg': a, name+'_high_mm': 1e3*d[2], name+'_off_mm': 1e3*np.hypot(d[0], d[1])})
    b = np.array([r.frame(f'biscuit_{k}')[1] for k in range(3)])-np.array(AT)-[*BOWL, 0]
    return dict(**out, biscuits_in=bool((np.hypot(b[:, 0], b[:, 1]) < .08).all() and (b[:, 2] < RIM).all() and (b[:, 2] > .01).all()),
                still=max(r.speed('cap'), r.speed('lid')) < .02, released=min(r.distance('hand', 'cap'), r.distance('hand', 'lid')) > .03, **num)
