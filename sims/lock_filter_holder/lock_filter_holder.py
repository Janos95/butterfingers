"""Source: https://hd-epic.github.io/ (dataset) | 2409–2417 s | Licence: CC BY-NC 4.0

Lock the filter holder into the espresso machine. HD-EPIC P07-20240531-101357, 2409-2417 s (CC BY-NC 4.0, non-commercial).

In the film a hand brings the holder up under the head of a small De'Longhi machine from the front left, lifts it into the ring without seeing the
lugs and turns the handle to the front until it hangs tight. Here the arm begins with the handle in the hand, 25 cm in front of the machine.

Hidden: the three lugs of the holder, the gaps in the ring they go up through and the ramps above it all lie inside the head, from both cameras.
What counts: 1 mm play sideways, about 2.4 degrees in turn at the gaps, about 2.5 mm in height under the ramps. Turned too early it stays below the
ring and falls when let go; that shows only then.

Sizes: 51 mm basket and three lugs are the maker's; the outside of the machine from its data sheet; ring, lugs and ramps judged by eye from two strips
of the film (the full film could not be fetched). Stand-in: the rubber gasket is a stiff ring on a spring, 100 N/mm. The path is my own, not the film's.

Checks (Franka path): passes 3 of 3 and with four rests of 10 s; doing nothing fails; 25 mm beside fails, all five ways; 0 of 32 random ways near the goal
pass; no contacts lost. Friction .8 between pads and handle (rubber on plastic, a guess) and .35 between holder and ring: with .5 at the handle
the heavy holder sagged by 5 mm in the jaws and slipped out.
"""
import numpy as np

SEAT = .200                                              # the free gasket's face above the counter, as in models/espresso_counter.py
START, YAW = (-.045, -.245, .135), 250.                  # the holder in the hand at the start: middle of its rim, where its handle points

scene = dict(
    title='Lock the metal filter holder level in the round opening of the espresso machine, with its handle pointing straight out to the front. It should hang tight when released.',
    task='hd_P07-20240531-101357', exposure=.4, holding=.026,
    objects=[
        dict(name='holder', model='espresso_filter_holder', at=list(START), yaw=YAW, mass=.42, friction=.64, glide=.35, roll=.0005),
        dict(name='machine', model='espresso_machine', at=[0, 0, 0], joints={'gasket': dict(mass=.05, friction=2., damping=60., stiffness=1.0e5, rest=0., mu=.5)}),
        dict(name='grinder', model='espresso_grinder', at=[.155, .19, 0]),
        dict(name='food_box', model='espresso_food_box', at=[-.30, .17, 0]),
        dict(name='counter', model='espresso_counter', at=[0, 0, 0]),
    ],
    views=[dict(eye=(-.52, -.62, .50), target=(-.01, -.06, .15), fov=42), dict(eye=(.36, -.60, .20), target=(-.01, -.04, .17), fov=42)],
)


def success(r):
    R, t = r.frame('holder')
    turn = (np.degrees(np.arctan2(R[1, 0], R[0, 0]))-270+180) % 360-180       # 0: the handle points straight to the front, minus: to the left
    press = r.angle('machine/gasket')                    # how far the rim has pushed the rubber in
    return dict(in_the_machine=np.hypot(t[0], t[1]) < .004 and abs(t[2]-SEAT) < .004, level=r.tilt('holder') < 2.5, handle_to_the_front=-12 < turn < 20, tight=press > .0002,
                released=np.linalg.norm(r.points('holder', 'hand'), axis=1).min() > .02, still=r.speed('holder') < .01, turn_deg=turn, press_mm=1e3*press, up_mm=1e3*(t[2]-SEAT), off_mm=1e3*np.hypot(t[0], t[1]))
