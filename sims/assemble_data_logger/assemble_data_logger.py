"""Source: https://doi.org/10.1016/j.ohx.2025.e00660 | 17–255 s | Licence: film GPL-3.0, paper CC BY 4.0

Put a data logger together: two small boards with 28 pins each plugged one over the other into the white board, the white board into its green tube, the lid on.

Recording: film of the paper "eLogUp" (HardwareX, doi 10.1016/j.ohx.2025.e00660, CC BY 4.0; the film on OSF 96zv2, GPL-3.0), 17 to 255 s; only watched, no picture of it is in here.
Sizes: the two small boards by their maker's drawing (25 mm wide, two rows of 14 pins 2.54 apart, rows 20.32 apart), the rest by proportion to them, +-8 %: white board 104 x 58, tube 118 across. Battery 805080, 50 x 80 x 8.
Guesses: play of the pins in their holes (.13 mm to every side), mouths of the holes .11 wider; length of the tube (141); play of the lid (.3 mm to each side); height of the lid's rim (9.5).
Letters: (d) boards one pin further along or turned round lie as flat and are covered by the next part; (b) 28 pins must find their holes at once.
STAND-IN: a wooden block with low lips holds the white board (.55 mm of play) instead of the person's left hand, and the tube stands fast instead of lying in it. Holes and pins have three sides instead of four, for the speed of the engine, with the same play. Four pins of each small board are bent and spring, and so hold it with about 5 N (worked out, not measured); really the 28 contacts in the holes spring and hold about 10 N.
Left out: the aerial, the charger, their wires and the solar panel; the battery is in the tube from the start and fixed there. No screws.
THE PATH IS OURS.
"""
import numpy as np

from engine.materials import MU, loose

STEP = .0101                                             # from a board to the one plugged onto it: 1.6 thick, sockets 8.5 high
TUBE, RIM, FLOOR = np.array([.03, .21, 0]), .141, .003
yaw = lambda d: [0., 0., np.sin(np.radians(d/2)), np.cos(np.radians(d/2))]
spring = dict(mass=.002, friction=.03, damping=1., mu=MU['metal'], stiffness=36000., rest=0.)
joints = dict(pa=spring, pb=spring)
scene = dict(
    title='Put the data logger together: the blue memory card board sits in the two black sockets of the white board and the radio board in the sockets on top of it, every pin in its hole, card slot and USB socket on the side away from the round coin cell. '
          'The white board stands with them in the green tube, and the green lid closes the tube without a gap.', task='assemble_data_logger', exposure=1.5,
    objects=[
        dict(name='card', model='card_board', at=[.02, -.15, .0083], quat=yaw(90), joints=joints, **loose('plastic', .022)),
        dict(name='radio', model='radio_board', at=[.13, -.14, .0083], quat=yaw(-90), joints=joints, **loose('plastic', .032)),
        dict(name='white', model='white_board', at=[-.003, 0, .0401], **loose('plastic', .075)),
        dict(name='tube', model='logger_tube', at=TUBE.tolist()),
        dict(name='lid', model='logger_lid', at=[-.16, .10, .0141], **loose('plastic', .065)),
        dict(name='table', model='logger_table', at=[0, 0, 0]),
        dict(name='room', model=('loft', dict(x0=-2.6, x1=2.6, y0=-2.6, y1=1.4)), at=[0, 0, -.74]),
    ],
    views=[dict(eye=(.52, .30, .50), target=(0, .03, .05), fov=50), dict(eye=(-.20, -.22, .22), target=(.01, -.02, .045), fov=42)],
)


def plugged(r, board, on):
    """How far the board is from its seat on the other one, in that one's axes: along the row, across, up (mm), and how far it is turned or tilted (degrees)."""
    R, p = r.frame(board)
    Q, o = r.frame(on)
    return 1e3*(Q.T @ (p-o)-[0, 0, STEP]), np.degrees(np.arccos(np.clip((np.trace(Q.T @ R)-1)/2, -1, 1)))


def success(r):
    # a board counts as plugged in with 6 of its 8 mm of pin in the holes, a pin beside its hole or half way in (3.8 mm up) does not
    c, a = plugged(r, 'card', 'white')
    d, b = plugged(r, 'radio', 'card')
    good = lambda v, w: bool(np.hypot(v[0], v[1]) < .8 and -.4 < v[2] < 2 and w < 4)
    R, o = r.frame('tube')
    p = np.vstack([r.points(n, 'tube') for n in ('white', 'card', 'radio')])
    q = r.local(r.track('lid')[-1][:3], 'tube')
    return dict(card_board_in_its_sockets=good(c, a), radio_board_in_its_sockets=good(d, b), in_the_tube=bool(p[:, 2].max() < RIM and np.hypot(p[:, 0], p[:, 1]).max() < .0575), lid_closed=bool(np.hypot(q[0], q[1]) < .001 and abs(q[2]-RIM) < .0008),
                still=max(r.speed(n) for n in ('lid', 'white')) < .02, let_go=np.linalg.norm(r.points('lid', 'hand'), axis=1).min() > .02 or r.released('lid', hands=('hand',), clearance=.002),
                card_x=c[0], card_y=c[1], card_z=c[2], radio_x=d[0], radio_y=d[1], radio_z=d[2], lid_z=1e3*(q[2]-RIM))
