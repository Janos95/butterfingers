"""Source: https://epic-kitchens.github.io/2024 (dataset) | 280–340 s, 396–408 s, 443–447 s | Licence: CC BY-NC 4.0

Put a filter coffee machine together: filter holder, white filter, glass pot, lid. a chain of five steps.

Recording: film P22_05 of EPIC-KITCHENS-55 (data.bris.ac.uk, CC BY-NC 4.0, non-commercial), 280 to 340 s, 396 to 408 s and 443 to 447 s. The person puts the black holder into the bucket, takes it out,
looks at its underside, turns it and tries again three times over 25 s; then sets in the white filter by its hoop and turns it till it goes down, pushes the pot under the bucket and shuts the lid. Coffee and water are left out.

What makes it hard: everything has to hold until the lid comes down. The holder's valve sits 14 mm off its middle and must find its hole in the floor of the bucket while the tab on the collar finds its notch; turned wrong or
not quite down it stands 5 to 8 mm too high and looks nearly right, black in black. The white filter ends in a narrow line and goes down only one way round (or half a turn on), its hoop has to be folded, the pot goes over a rim of 4 mm and under
the valve with 9 mm to spare, and the lid shuts flat only if holder and filter are both down.

Sizes: estimated from the film against the hands (within about 10 %): bucket 127 mm inside, holder 124 mm, pot 124 mm across and 110 mm high. Weights are guesses: machine 1.9 kg, holder 110 g, filter 49 g, pot 300 g.
STAND-IN: the shape of tab, notch and valve and all plays are ours (collar 1.5 mm a side, valve 2.5 mm, tab 1.3 mm); the bucket is fixed to the machine and does not swing; the valve does not open; no plug, no water, no coffee; the filter hangs in a plain rack.
Checked: doing nothing 0, the path (67 s) passes, 2.5 cm aside 0 of 8, 1 mm aside 5 of 8, 2 mm 5, 3 mm 3, 5 mm 0; it passes with 16 rests of 10 s and with six of 60 s (over the bucket, half in, filter in the air, half in, pot in the air, under the
valve): the pot creeps .3 mm in the grip in a minute, nothing else; no contact lost on the path (in 1 of 48 others for a moment). 48 of 48 paths pass that wiggle the holder by 1 mm and 2 degrees while it goes down, 11 of 32 that do so only now and then. The path is ours; the outside camera is placed by hand.
"""
import numpy as np
from engine.compile import mat_quat, quat_mat
from engine.materials import hinge, loose

RING, KEY, RACK = .2450, 40., .1070                      # as in models/toast_and_tools.py
START = [.10, -.13, RING+.155], -70.                     # the holder in the hand at the start: its place, where its tab points
WHITE = [.29, -.02], 20.                                 # the white filter in the dish rack, how its hoop is turned
POT = [-.25, -.10], -105.                                # the glass pot, where its handle points

scene = dict(
    title='Put the coffee machine together. In the end the black filter holder you are holding sits level and all the way down in the round bucket with the small tab on its side in the notch of the rim, the white filter sits all the way down in it with its handle folded flat, the glass pot stands on the round hot plate, and the lid of the machine is shut flat', task='filter_holder_in', start_over='path first', exposure=1., clearance=1.,
    holding=.0030,
    objects=[
        dict(name='holder', model='black_filter_holder', at=START[0], yaw=START[1], **loose('plastic', .11)),
        dict(name='white', model='white_filter', at=[*WHITE[0], RACK-.0341+.0002], yaw=WHITE[1], **loose('plastic', .042), joints={'hoop': hinge(.007, .05, 'plain', friction=.001)}),
        dict(name='pot', model='glass_pot', at=[*POT[0], .0002], yaw=POT[1], **loose('glass', .30)),
        dict(name='machine', model='coffee_machine', at=[0, 0, .0001], **loose('plastic', 1.9), joints={'lid': hinge(.09, .16)}),
        dict(name='rack', model='black_dish_rack', at=[*WHITE[0], 0], yaw=0),
        dict(name='table', model='toast_counter', at=[0, -.02, 0]),
        dict(name='room', model='piggy_room', at=[0, 0, 0]),
    ],
    views=[dict(eye=(.62, -.64, .78), target=(.02, -.02, .18), fov=44)],
)


def success(r):
    Q, q = r.frame('machine')
    def there(name, R0=Q, o=q):
        R, t = r.frame(name)
        M = R0.T @ R
        return R0.T @ (t-o), np.degrees(np.arccos(np.clip(M[2, 2], -1, 1))), np.degrees(np.arctan2(M[1, 0], M[0, 0]))
    p, lean, turn = there('holder')
    turn = (turn-KEY+180) % 360-180
    w, tilt, _ = there('white', *r.frame('holder'))
    g, slant, _ = there('pot')
    hoop, lid = [np.degrees(r.states[-1, r.index(k), 13]) for k in ('white/hoop', 'machine/lid')]
    return dict(holder_down=1e3*(p[2]-RING) < 1.2 and lean < 1., tab_in_notch=abs(turn) < 4, white_down=1e3*w[2] < 1.5 and np.hypot(*w[:2]) < .004 and tilt < 1.2, hoop_flat=abs(hoop) > 80, pot_on_plate=np.hypot(*g[:2]) < .0105 and abs(g[2]-.0345) < .0015 and slant < 1.5, lid_shut=lid < 1.5,
                machine_stands=r.tilt('machine') < 2, still=max(r.speed(k) for k in ('holder', 'white', 'pot')) < .03, holder_mm=1e3*(p[2]-RING), turned_deg=turn, white_mm=1e3*w[2], white_deg=tilt, hoop_deg=hoop, pot_off_mm=1e3*np.hypot(*g[:2]), pot_up_mm=1e3*g[2], lid_deg=lid)
