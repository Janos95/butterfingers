"""Source: https://archive.org/details/i-made-a-lego-figet-and-i-will-show-you-how-to-build-it | 560–752 s | Licence: PUBLIC DOMAIN

Finish a crank toy of plastic bricks: two sliders under a beam, crosswise in two grooves.

Recording: Internet Archive, i-made-a-lego-figet-and-i-will-show-you-how-to-build-it, VID_20230915_071612, 560-752 s (Public Domain Mark 1.0): slider, black disc and beam held together by a pin, the same again, both sliders into the crossing
grooves, the beam turned round. Counted at 735-748 s: three free holes between the pins.
2.5 TIMES LIFE SIZE (one stud 20 mm), so that the jaws can hold the parts. Sizes by the studs; plays .3 mm a side in the grooves, .25 mm in the holes (GUESSES), masses, friction.
STAND-INS: the base is fixed to the table (loose it made the sim several times slower); the pins go in without a push fit, so nothing hangs from the beam when it is lifted. THE ORDER OF OUR PATH differs from the film: sliders into the grooves first, pins from above last.
"""
import numpy as np


def yaw(d):
    return [0., 0., float(np.sin(np.radians(d)/2)), float(np.cos(np.radians(d)/2))]


BASE = np.array([0, .03, 0])
SLIDER = [([-.215, -.06, 0], 70), ([-.225, .09, 0], 100)]
DISC = [([.20, -.055, .004], 0), ([.235, .02, .004], 0)]
PIN = [([.185, .10, .0175], 0), ([.24, .115, .0175], 0)]
BEAM = ([.0, -.155, .0095], 6)
scene = dict(
    title='Finish the crank toy: one white slider lies in each of the two crossing grooves, a black disc lies on each slider, and the long beam lies level on both discs; a blue pin goes through beam and disc down into each slider '
          'until it is flush with the top of the beam. Exactly three holes of the beam stay free between the two pins. '
          'Then turn the beam half way round on the base, so that both sliders run through the middle of the cross, and let go. Everything is still together then.',
    task='crank_toy', exposure=.8, clearance=.25,
    objects=[
        *[dict(name=f'slider_{i+1}', model='crank_slider', at=p, quat=yaw(a), mass=.030, friction=.25) for i, (p, a) in enumerate(SLIDER)],
        *[dict(name=f'disc_{i+1}', model='crank_disc', at=p, mass=.012, friction=.3) for i, (p, a) in enumerate(DISC)],
        *[dict(name=f'pin_{i+1}', model='crank_pin', at=p, mass=.008, friction=.2) for i, (p, a) in enumerate(PIN)],
        dict(name='beam', model='crank_beam', at=BEAM[0], quat=yaw(BEAM[1]), mass=.070, friction=.3),
        dict(name='base', model='crank_base', at=BASE.tolist()),
        dict(name='table', model='game_desk', at=[0, 0, 0]),
        dict(name='room', model='assembly_room', at=[0, 0, 0]),
    ],
    views=[dict(eye=(0, -.62, .60), target=(0, .0, .02), fov=48), dict(eye=(.25, -.30, .30), target=(.02, .03, .02), fov=45)],
)


def turned(r):
    """Degrees the beam has been turned with both pins down: the direction of its long side, whichever face is up."""
    P = [r.states[:, r.index(n)].astype(float) for n in ('beam', 'pin_1', 'pin_2')]
    down = np.all([np.abs(1e3*p[:, 2]-h) < 2 for p, h in zip(P, (36, 27.5, 27.5))], axis=0)
    x, y, z, w = P[0][down, 3:7].T; a = np.arctan2(2*(x*y+z*w), 1-2*(y*y+z*z))
    a = np.unwrap(a); return float(np.degrees(np.ptp(a))) if len(a) else 0.


def success(r):
    """All in millimetres in the frame of the base."""
    at = {}; ax = {}
    for n in ('slider_1', 'slider_2', 'disc_1', 'disc_2', 'pin_1', 'pin_2', 'beam'):
        R, p = r.frame(n); at[n] = 1e3*r.local(p, 'base'); ax[n] = R
    B = ax['beam']; far = lambda a, b: np.linalg.norm(at[a][:2]-at[b][:2])
    S = ['slider_1', 'slider_2']; along = [abs(ax[s][0, 0]) for s in S]
    in_groove = [abs(at[s][2]-8) < .8 and ax[s][2, 2] > .999 and (abs(at[s][1]) < .6 and a > .999 if a > .7 else abs(at[s][0]) < .6 and abs(ax[s][1, 0]) > .999) for s, a in zip(S, along)]
    disc = [min(('disc_1', 'disc_2'), key=lambda d: far(d, s)) for s in S]; pin = [min(('pin_1', 'pin_2'), key=lambda d: far(d, s)) for s in S]
    hole = [B[:, 0]@(at[p]-at['beam'])/20 for p in pin]; side = [B[:, 1]@(at[p]-at['beam']) for p in pin]
    near = min(np.linalg.norm(r.points(n, 'hand'), axis=1).min() for n in at)
    return dict(sliders_in_the_grooves=bool(all(in_groove) and (along[0] > .7) != (along[1] > .7)), discs_on=bool(disc[0] != disc[1] and all(far(d, s) < 1.5 and abs(at[d][2]-22.5) < .8 for d, s in zip(disc, S))),
                beam_level=bool(abs(at['beam'][2]-36) < .8 and abs(B[2, 2]) > .9998), pins_in=bool(pin[0] != pin[1] and all(far(p, s) < 1. and abs(at[p][2]-27.5) < 1. for p, s in zip(pin, S))),
                three_free=bool(max(abs(v) for v in side) < 1. and abs(abs(hole[0]-hole[1])-4) < .1), half_a_turn=turned(r) > 165, still=max(r.speed(n) for n in at) < .02, let_go=bool(near > .01),
                pin_1_mm=float(at['pin_1'][2]-27.5), pin_2_mm=float(at['pin_2'][2]-27.5), beam_mm=float(at['beam'][2]-36), hole_1=float(hole[0]), hole_2=float(hole[1]), turned_deg=turned(r))
