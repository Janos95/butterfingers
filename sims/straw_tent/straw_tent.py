"""Source: https://archive.org/details/Scam_School_12 | 196–212 s | Licence: CC BY-NC-SA 3.0

A bar puzzle: two straws, one of them folded in its middle, stand only by leaning on each other. A third straw goes in between, pushes the folded one away until the red one drops under its fold, and lifts both at once.

Film: Scam School 12 (Revision3, archive.org/details/Scam_School_12, CC BY-NC-SA 3.0: non-commercial, share alike), 196 to 212 s: one hand does it in a few seconds, with a replay close up.
Measured in the replay with the unfolded napkin (taken as 250 mm square) as the ruler: all three legs rise at 45 to 50 degrees, the top is 80 to 90 mm above the napkin, legs of 105 to 125 mm (here 110), the fold about 72 degrees, straws 6 mm.
Guesses: length of the napkin's side, places of the pile and of the loose straw (the person has it in the hand already), friction of straw ends on the napkin .6 (at 47 degrees the tent stands only with more than .47), of straw on straw .25.
STAND-IN: the straws are stiff and closed, the fold is round and not flat; the two in the tent weigh ten times the real 0.3 and 0.55 g, the loose one 5 g instead of 0.5: the engine cannot hold lighter things still. Weight falls out of the tent's
balance, so it stands and falls as a light one does. In the film both straws are laid on the pile at the end; here they are held up, because on the pile nobody could tell whether they were lifted together. The path is ours.
"""
import numpy as np

from engine.materials import loose

WHITE, RED = (.90, .90, .88), (.72, .03, .06)
GRIP = .6                                                # straw ends on a paper napkin
TOP = .0004                                              # the napkin's top


def _quat(*axes):
    """Quaternion (xyzw) of the rotation whose columns are these."""
    m = np.stack(axes, 1)
    w = np.sqrt(max(0, 1+np.trace(m)))/2
    return [(m[2, 1]-m[1, 2])/(4*w), (m[0, 2]-m[2, 0])/(4*w), (m[1, 0]-m[0, 1])/(4*w), w]


_up, _d = np.array([-.42139, 0, .90688]), np.array([np.cos(np.radians(46)), 0, np.sin(np.radians(46))])          # the folded straw leans by 25 degrees, the red one rises by 46
Y = np.array([0, 1., 0])

scene = dict(
    title='Hold the red straw and the folded white straw hanging together from the loose straight white straw, both at least 10 cm clear of the table. Keep the gripper clear of the two hanging straws.', task='scamschool_12', exposure=.8,
    objects=[
        dict(name='red_straw', model=('straight_straw', dict(length=.11226, rgb=RED)), at=[-.04410, 0, .04285], quat=_quat(_d, Y, np.cross(_d, Y)), **loose('plastic', .0028, glide=GRIP)),
        dict(name='folded_straw', model='folded_straw', at=[0, 0, .08319], quat=_quat(np.cross(Y, _up), Y, _up), **loose('plastic', .0055, glide=GRIP)),
        dict(name='loose_straw', model='straight_straw', at=[-.005, .257, .0130], yaw=90, **loose('plastic', .005, glide=GRIP)),
        dict(name='pile', model='stacked_napkins', at=[-.005, .2145, 0]),
        dict(name='napkin', model='napkin', at=[-.015, 0, 0]),
        dict(name='table', model='bar_table', at=[0, 0, -.0001]),
        dict(name='room', model='assembly_room', at=[0, 0, 0]),
    ],
    views=[dict(eye=(-.05, -.50, .38), target=(-.01, .02, .03), fov=45), dict(eye=(.42, -.25, .30), target=(-.02, .02, .03), fov=45)],
)


def success(r):
    low = {n: r.points(n)[:, 2].min() for n in ('red_straw', 'folded_straw')}
    return dict(red_up=low['red_straw'] > .10, folded_up=low['folded_straw'] > .10, untouched=min(np.linalg.norm(r.points(n, 'hand'), axis=1).min() for n in low) > .04,
                still=max(r.speed(n) for n in low) < .15)
