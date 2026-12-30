"""Source: https://huggingface.co/datasets/unitreerobotics/G1_Dex1_Assemble_The_Watch_Band (dataset) | 18–53 s | Licence: Apache-2.0

Slide the end of a watch band sideways into the groove of the watch until it stands even on both sides.
Recording: unitreerobotics/G1_Dex1_Assemble_The_Watch_Band (Hugging Face, Apache-2.0), episode 50, 18 to 53 s: one hand holds the watch in the air, the other the band by its end; it tries several times before the bar goes in.

Sizes from the pictures against the case (44 mm long): bar 29 mm, mouth of the groove about 2.7 mm, bar about 3.3 mm, band 2.2 mm thick and 21 mm wide. So the bar cannot be pushed in from the front, only from the side.
Guesses: .2 mm of room around the bar (too small for the pictures), silicone of 2 MPa, friction .9 of the band and .4 of the hard bar, weights.
Stand-ins: the soft band is seven stiff pieces of its true size on joints with the springs of a silicone strip (bending E w t^3/9 = 5e-5, twist G w t^3/3 = 5e-5 N m2, .1 of the swing lost): so it bends and twists between the hand and
the hard end, but it is not squeezed; the piece in the hand weighs 6 g instead of 1.2, lighter ones are thrown out of the jaws. A strip of finite elements sewn to the hard end (engine/strands.py) passed too (1 mm off 1 of 4), but ran at .02 of real time. The watch stands in a fixed cradle for the second hand (its near groove is free on all sides). A click in the middle of the groove, as such watches have, is not seen in the video and is left out: friction holds the bar.

THE PATH IS OURS. Checked: 2 of 2, with rests 1 of 1, hand 1 mm off 2 of 4, 2 mm 1 of 4, 3 mm 0 of 4, 5 mm 1 of 4, 25 mm 0 of 4, nothing 0.
The hard end hangs 1.3 mm below the hand's middle. With the jaws commanded .5 mm shut or less the band shifts 2 mm in the hand and the path fails.
"""
import numpy as np

from engine.materials import loose

HIGH = .17                                               # the groove above the table
BEGIN = [-.075, -.012, HIGH+.012]                        # the bar's middle at the start: beside the watch, held by the hand
STIFF = 5e-5                                             # N m2, bending and twisting of the band


def piece(length, mass, damp):
    return dict(mass=mass, friction=0., damping=damp, mu=.9, stiffness=STIFF/length, rest=0.)


scene = dict(
    title='The hand holds the pink watch band just behind its hard end. Slide the bar at the end of the band sideways into the groove on the near side of the watch, until it stands even with the watch on both sides, then let go of the band',
    task='attach_watch_band', exposure=1.5, floor=-.74, holding=.0022,
    objects=[
        dict(name='band', model='round_band', at=BEGIN, **{**loose('rubber', .003), 'friction': .4},
             joints=dict(twist=piece(.0083, .0003, 1e-5), bend=piece(.0083, .0003, 1e-5), held=piece(.0083, .006, 1e-5), **{f'tail_{i}': piece(.014, .0007, 2e-5) for i in (1, 2, 3, 4)})),
        dict(name='watch', model='watch', at=[0, 0, HIGH]),
        dict(name='desk', model='watch_desk', at=[0, 0, 0]),
        dict(name='room', model='round_table_room', at=[0, 0, 0]),
    ],
    views=[dict(eye=(-.12, -.22, HIGH+.13), target=(-.01, 0, HIGH), fov=42), dict(eye=(.16, -.20, HIGH+.10), target=(0, 0, HIGH), fov=42)],
)


def success(r):
    M, o = r.frame('band')
    ends = r.local(o+np.outer([-.0145, .0145], M[:, 0]), 'watch')
    return dict(in_groove=np.linalg.norm(ends[:, 1:], axis=1).max() < .0006 and M[2, 2] > .7, even=abs(ends[:, 0].mean()) < .0015, released=np.linalg.norm(r.points('band', 'hand'), axis=1).min() > .03,
                still=r.speed('band') < .03, off_middle_mm=1e3*ends[:, 0].mean(), off_axis_mm=1e3*np.linalg.norm(ends[:, 1:], axis=1).max())
