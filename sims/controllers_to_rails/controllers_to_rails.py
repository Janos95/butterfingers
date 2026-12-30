"""Source: https://holoassist.github.io/ (dataset) | 77–129 s | Licence: CDLA-Permissive-2.0

Take both controllers off the game console and push each one onto the strap rail with its own sign.

Recording: HoloAssist z183-sep-08-22-switch (CDLA-Permissive-2.0), 77-129 s: red one off with the release button on its back, blue one off, red onto the plus rail (first tried with the other), blue onto the minus rail.
The person holds the console in the hand; here it stands on its own kickstand. Sizes: console 173 x 102 x 14 mm, controllers 102 x 34 x 14 mm as published, rail section and spring as in red_pad_rail.
GUESSES: runner 2.4 x 7.4 mm in a channel of 3.0 x 8.0 mm; catch .9 mm deep; button and catch are one part on a slant; place and size of the button (6 mm, 1.8 mm out, 34 mm above the middle); rails 104 mm, 14 g.
The cords of the rails are left out. Both paths are ours.
"""
import numpy as np

from engine.materials import loose

CATCH = dict(mass=.0004, friction=.02, damping=.4, mu=.05, stiffness=1200., rest=-.00025)
UP = [0.573576, 0.0, 0.0, 0.819152]
scene = dict(
    title='Take the red and the blue controller off the game console and push each one onto the black rail with the same sign: red onto plus, blue onto minus. At the end each rail covers the flat side of its controller '
          'from end to end, is pushed on all the way and locked there, and nobody holds them any more.',
    task='switch_straps', hands=2, head=[0, -.62, .62], exposure=.7, clearance=.30,
    objects=[
        dict(name='red', model='red_switch_pad', at=[.1037, .1, .05052], quat=UP, **loose('plastic', .050), joints=dict(tooth=CATCH)),
        dict(name='blue', model=('red_switch_pad', dict(s=-1)), at=[-.1037, .1, .05052], quat=UP, **loose('plastic', .050), joints=dict(tooth=CATCH)),
        dict(name='console', model='switch_console', at=[0, .1, .05052], quat=UP, **loose('plastic', .297)),
        dict(name='plus', model='strap_rail', at=[-.23, -.1, -.0178], quat=[.5, .5, -.5, .5], **loose('plastic', .014)),
        dict(name='minus', model=('strap_rail', dict(s=-1)), at=[.23, -.1, -.0178], quat=[.5, -.5, .5, .5], **loose('plastic', .014)),
        dict(name='table', model='game_desk', at=[0, 0, 0]),
        dict(name='room', model='assembly_room', at=[0, 0, 0]),
    ],
    views=[dict(eye=(0, -.74, .70), target=(0, -.03, .06), fov=50), dict(eye=(.05, -.30, .32), target=(0, 0, .05), fov=55)],
)


def on(r, pad, rail, s):
    R, t = r.frame(pad)
    runner = np.array([[-.0215*s, y, z] for y in (-.0438, .044) for z in (-.0037, .0037)])
    err = r.local(runner@R.T+t, rail)-runner
    tip = r.points(f'{pad}/tooth', rail)
    return np.abs(err).max(), (-s*tip[:, 0]).max()


def success(r):
    a, b = on(r, 'red', 'plus', 1), on(r, 'blue', 'minus', -1)
    hands = [np.linalg.norm(r.points(n, h), axis=1).min() for n in ('red', 'blue', 'plus', 'minus') for h in ('hand', 'hand2')]
    return dict(red_on_plus=a[0] < .0009, red_locked=a[1] > .0233, blue_on_minus=b[0] < .0009, blue_locked=b[1] > .0233, still=max(r.speed('red'), r.speed('blue')) < .02, let_go=min(hands) > .02,
                red_mm=1e3*a[0], blue_mm=1e3*b[0], red_catch=1e3*a[1], blue_catch=1e3*b[1])
