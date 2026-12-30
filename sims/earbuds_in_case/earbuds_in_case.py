"""Source: https://huggingface.co/datasets/unitreerobotics/G1_Dex1_Store_Earphones (dataset) | 13–34 s | Licence: Apache-2.0

Put two earbuds into their open charging case, stems down, and shut the lid.

Recording: unitreerobotics G1_Dex1_Store_Earphones, episode 5, 13-34 s (Apache-2.0). A robot with two grippers: the left one holds the open case at its front and back all the time, the right one takes one bud after the
other by the head from the table, turns it stem down, starts the stem in its hole, lets go (the bud drops the rest of the way) and tips the lid shut from behind.
They are Apple's AirPods of the third kind: bud 30.8 x 18.3 x 19.2 mm and 4.28 g, case 46.4 x 54.4 x 21.4 mm by its data sheet. From the wrist pictures, with the case's depth as the ruler: bowls 17.5 x 16 mm, 26 mm
apart, stem holes at the back and to the outside, heads standing 10.5 mm out of the rim, lid open by about 115 degrees. The two buds are mirror pictures: put into the wrong hole they fall out again (tried).
STAND-IN: a small bench clamp holds the case where the second gripper held it. Real magnets, which pull the bud in for the last millimetres and hold the lid open and shut, are left out: weight does both here.
The bowl's floor lies free: a bud stands on the end of its stem.
What makes it hard: the stem's hole lies under bud and jaws, white in white. A bud put in more than about 4 degrees or .4 mm askew stays lying on the rim. Of 16 paths up to 4 degrees off 11 pass, with 10 s rests 12.
`physics` iterations 12: with the usual 4 the light buds slipped round by up to 6 degrees while the jaws closed and while the hand moved (never at rest: .7 degrees in 60 s at most), which no real rubber pad allows; with 12 it is about 1 degree.
The cream laminate, laptop and covered pack follow the head camera. Their positions, screen contents, light fixtures and surfaces outside the recording are estimates.
Guesses: .35 mm of play all round, stem 6.2 mm thick, two shallow recesses in a shared lid cavity, 8 g of lid, friction, places of the buds on the table.
"""
import numpy as np
from engine.compile import mat_quat
from engine.materials import hinge, loose
RIM = .0374
CASE = np.array([0., .10, RIM])
SEAT = np.array([[-.0130, 0, .0019], [.0130, 0, .0019]])  # middle of each head in the case, left and right


def lying(x, y, turn, droop=2.4, z=.0082):
    """An earbud on its back: front up, stem level; turn: where the stem points, degrees from +x."""
    a, d = np.radians(turn), np.radians(droop)
    out = np.array([np.cos(a)*np.cos(d), np.sin(a)*np.cos(d), -np.sin(d)])                 # along the stem
    up = np.array([np.cos(a)*np.sin(d), np.sin(a)*np.sin(d), np.cos(d)])
    R = np.column_stack([np.cross(-up, -out), -up, -out])
    return dict(at=[x, y, z], quat=mat_quat(R).tolist())


scene = dict(title='Put the two white earbuds into the open charging case, stems down, each into its own hole, and close the lid', task='earbuds_in_case', physics=dict(iterations=12), objects=[
    dict(name='left', model=('earbud', dict(side=-1)), **lying(-.055, -.045, -104), **loose('plastic', .00428)),
    dict(name='right', model=('earbud', dict(side=1)), **lying(.045, -.025, -72), **loose('plastic', .00428)),
    dict(name='case', model='bud_case', at=CASE.tolist(), joints={'lid': dict(hinge(.008, .0214), friction=.0001, damping=.00001)}),
    dict(name='clamp', model='case_clamp', at=CASE.tolist()),
    dict(name='table', model='audio_bench', at=[.1, .3, 0]),
    dict(name='room', model='audio_room', at=[0, 0, -.74])],
    views=[dict(eye=(.16, .02, .16), target=(0, .07, .03), fov=42)])


def success(r):
    lid, out = r.angle('case/lid'), {}
    for n, p in zip(('left', 'right'), SEAT):
        out[f'{n}_in'] = bool(np.linalg.norm(r.frame(n)[1]-CASE-p) < .0015 and r.tilt(n) < 6)
    return dict(**out, lid_shut=lid < 3, still=max(r.speed(n) for n in ('left', 'right')) < .02, released=min(np.linalg.norm(r.points(n, 'hand'), axis=1).min() for n in ('left', 'right')) > .01, lid_deg=lid)
