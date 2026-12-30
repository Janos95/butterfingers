"""Source: https://archive.org/details/AssemblyLinesPodcast116.mp4 | 3:48–4:10 | Licence: CC BY-NC-SA 3.0

a chain. The drive belt of an open cassette player goes round four wheels as a drawing beside it shows, then the circuit board is folded shut over it. Two arms.

From Assembly Lines Podcast 116, archive.org/details/AssemblyLinesPodcast116.mp4, 3:48 to 4:10 (CC BY-NC-SA 3.0): the maker lays a thin round belt over both brass flywheels, the small black wheel and the motor's
pulley of a portable Sony player, shows its way drawn on squared paper, and folds the green board back over it.
The way: left flywheel, small black wheel and motor inside the loop, the right flywheel outside, its north side in the groove. The way is 465 mm long, the belt 405 mm: it is stretched by 15 %.
What is hard: (a) wrong ways stay on just as neatly: round the outside of everything (the right flywheel inside the loop, 415 mm), past the small black wheel (433 mm), and crossed over itself with the belt in all four grooves (473 mm, our own path
fell into it); (b) while one end is pulled the rest jumps out of the grooves; (d) the board hides it all.
Our path: both hands take the loop; round the left wheel; a finger pushes both runs behind the right flywheel; over the small wheel to the motor; one run is lifted over the small wheel and carried back, the grip shut, to where the belt runs straight (let go beyond the wheel it climbs up the finger and jumps); board shut. 43 s.
STAND-INS: the player is drawn 1.8 times as large as the real one, so that the fingers of a Franka get between the wheels; the wheels stand further apart, their grooves are 2 to 3 mm deep and there is a socket under each wheel, so that the belt cannot
slip below it. The belt is a flat band of 1.8 x 1.4 mm (rubber, 1 MPa), the real one is round. The motor's pulley and the small wheel turn as heavily as if they weighed 40 and 20 g.
Guessed: all sizes (from the hand in the picture), weights, frictions, the pull of the belt (about .4 N).
"""
import numpy as np

from engine.strands import strip

AT = np.array([.035, 0.])                                # the middle of the right flywheel
WHEELS = dict(left=(-.0982, -.0054, .0216), right=(0., 0., .0207), idler=(.031, .024, .0100), motor=(.0359, -.0322, .0038))         # middle and radius at the bottom of the groove (models/computer_and_blender.py)
GROOVE = .024                                            # its height
N, LONG = 100, .405
turn = -2*np.pi*np.arange(N)/N
belt = strip('belt', np.c_[LONG/2/np.pi*np.cos(turn), -.200+LONG/2/np.pi*np.sin(turn), np.full(N, .0024)], [0, 0, 1], LONG, .0018, .0014, 1e6, 1150, .7, closed=True, colour=(.025, .025, .028))
scene = dict(
    title='Put the black drive belt into the cassette player the way it is drawn on the paper, in the grooves of all four wheels: the two brass flywheels, the small black wheel and the small brass wheel on the motor. '
          'Then fold the green board shut over it and let go.',
    task='belt_in_player', exposure=1.4, hands=2, head=[0, -.5, .6],
    objects=[dict(name='player', model='tape_player', at=[*AT, .0004], mass=1.3, friction=.6,
                  joints=dict(left=dict(mass=.06, friction=.001, damping=1e-4), right=dict(mass=.06, friction=.001, damping=1e-4), idler=dict(mass=.02, friction=.0006, damping=5e-5),
                              motor=dict(mass=.04, friction=.001, damping=5e-5), board=dict(mass=.09, friction=.004, damping=.08))),
             dict(name='drawing', model='belt_drawing', at=[0, 0, 0]), dict(name='counter', model='player_counter', at=[0, 0, 0]), dict(name='room', model='room', at=[0, 0, 0])],
    sheets=[belt],
    marks=dict(drawing=[[-.235, -.275, .001], [-.100, -.275, .001], [-.100, -.200, .001], [-.235, -.200, .001]]),
    views=[dict(eye=(-.03, -.50, .42), target=(-.03, -.06, .0), fov=44), dict(eye=(.18, -.20, .25), target=(.03, 0, .02), fov=40)])


def laid(m):
    """How the closed line m (n, 3), in the player's frame, runs round the wheels: for each wheel its turns round it, its share of the way's arc in the groove, and how far it is off the groove's height."""
    a, b = m, np.roll(m, -1, 0)
    out = {}
    for k, (x, y, r) in WHEELS.items():
        p, q = a[:, :2]-[x, y], b[:, :2]-[x, y]
        turns = np.arctan2(p[:, 0]*q[:, 1]-p[:, 1]*q[:, 0], (p*q).sum(1)).sum()/2/np.pi
        t = np.linspace(0, 1, 6)[:-1, None, None]
        s = (p*(1-t)+q*t).reshape(-1, 2)
        z = (a[:, 2:]*(1-t)+b[:, 2:]*t).ravel()
        near = np.hypot(*s.T) < r+.0021
        out[k] = round(float(turns)), 1e3*near.sum()*np.linalg.norm(q-p, axis=1).mean()/5, 1e3*np.abs(z[near]-GROOVE).max() if near.any() else 99.
    d, e = b-a, a[None]-a[:, None]                       # does it cross itself, seen from above?
    det = d[:, None, 0]*d[None, :, 1]-d[:, None, 1]*d[None, :, 0]
    det = np.where(abs(det) < 1e-15, 1e-15, det)
    u, v = (e[..., 0]*d[None, :, 1]-e[..., 1]*d[None, :, 0])/det, (e[..., 0]*d[:, None, 1]-e[..., 1]*d[:, None, 0])/det
    i = abs(np.subtract.outer(np.arange(len(m)), np.arange(len(m))))
    cross = (u > 0) & (u < 1) & (v > 0) & (v < 1) & (i > 1) & (i < len(m)-1)
    return out, int(cross.sum())//2


ARC = dict(left=46, right=35, idler=15, motor=10)        # mm of belt in or just before the groove; the right way has 92, 54, 29 and 20, about half of it is asked


def success(r):
    s = r.sheet('belt')
    way, crossed = laid(r.local(s.p, 'player').reshape(N, 2, 3).mean(1))
    inside = [way[k][0] for k in ('left', 'idler', 'motor')]
    tips = np.array([r.frame(h)[1] for h in ('hand', 'hand2')])
    b = r.local(tips, 'player/board')                    # the board is a plate from (-.112, -.184, -.010) to (.112, .002, .0016) in its own frame
    off_board = np.linalg.norm(b-np.clip(b, [-.112, -.184, -.010], [.112, .002, .0016]), axis=1).min()
    return dict(round_the_wheels=abs(sum(inside)) == 3 and way['right'][0] == 0 and not crossed,
                in_grooves=all(way[k][1] > ARC[k] and way[k][2] < 2.2 for k in WHEELS),
                board_shut=r.angle('player/board') < 4, standing=r.tilt('player') < 3, still=s.still() < .005 and r.speed('player/board') < .01,
                released=min(np.linalg.norm(s.p-o, axis=1).min() for o in tips) > .012 and off_board > .012,
                **{f'{k}_{n}': way[k][i] for k in WHEELS for i, n in enumerate(('turns', 'arc_mm', 'off_mm'))}, crossed=crossed, board_deg=r.angle('player/board'))
