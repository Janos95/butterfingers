"""Source: https://huggingface.co/datasets/dopaul/pcb_placement_v1 (dataset) | 1.5–20.5 s | Licence: Apache-2.0

Take the circuit board out of the grey box and lay it on the black test fixture so that its two holes go over the two pins.

Recording: dopaul/pcb_placement_v1 on Hugging Face (Apache-2.0), episode 0, 1.5-20.5 s: a recorded robot with two arms, one takes the board out, the other lays it down. Here one hand does both.
Sizes from the pictures, +-10 %: board 128 x 32 x 1.6 mm with two holes on its middle line, box, fixture with finger notches, press beside it. GUESSES: the pins (never seen in the film; the board's two holes are),
3.0 mm in holes of 3.4 mm, 3.4 mm high; the board's weight, 30 g (12 g of bare board and its parts). The path is ours.
"""
import numpy as np

from engine.materials import loose

TOP = .062
scene = dict(
    title='Lay the circuit board from the grey box flat on the black test fixture, parts up, with both of its holes over the two steel pins.', task='pcb_placement', exposure=.8, clearance=.2,
    objects=[
        dict(name='board', model='circuit_board', at=[-0.28, -0.01031, 0.06713], quat=[-0.64279, 0.0, 0.0, 0.76604], **loose('plastic', .030)),
        dict(name='box', model='grey_box', at=[-.3005, 0, 0]),
        dict(name='fixture', model='black_fixture', at=[0, 0, 0]),
        dict(name='table', model='circuit_board_table', at=[0, 0, 0]),
        dict(name='room', model='assembly_room', at=[0, 0, 0]),
    ],
    views=[dict(eye=(-.10, -.70, .65), target=(-.12, -.02, .06), fov=38), dict(eye=(.10, -.30, .30), target=(0, 0, .06), fov=40)],
)


def success(r):
    p = r.points('board', 'fixture')
    b = r.local(r.track('board')[-1][:3], 'fixture')
    R = r.frame('board')[0]
    low = p[:, 2].min()-TOP
    flat = np.degrees(np.arccos(np.clip(R[2, 2], -1, 1)))
    away = np.linalg.norm(r.points('board', 'hand'), axis=1).min()
    return dict(on_the_pins=abs(b[0]) < .0008 and abs(b[1]) < .0008 and R[1, 1] > .999, flat=flat < .4, down=-.0006 < low and b[2]-TOP < .0006, still=r.speed('board') < .02, let_go=away > .02,
                x_mm=1e3*b[0], y_mm=1e3*b[1], height_mm=1e3*(b[2]-TOP), tilt_deg=flat)
