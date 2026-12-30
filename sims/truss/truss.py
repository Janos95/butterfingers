"""Source: https://zenodo.org/records/5158465 | 156.5–198 s | Licence: CC BY 4.0

Put a flat wooden truss together from six parts that hold each other without glue or screws.

Recording: the film to "Rule-based generative design of translational and rotational interlocking assemblies" (Zenodo 5158465, CC BY 4.0): two hands push and turn the laser-cut parts of a small truss into each other on a table, one
after the other, and lift the finished truss by one end. World: the table's top is z = 0, the middle of the finished truss the origin, the person at -y.
Measured: outlines and both sheets' cut lines, from above where the truss lies finished and from below where it is lifted (three pictures fit one drawing within 2 pixels, .7 mm); the way each part goes in: long brace,
left top beam and upright straight, right brace and right top beam turned. GUESSED: the size (beams 33 mm wide, from the fingers beside them, +-10 %; the whole is then 434 x 143 mm), 8 mm thick in two sheets of 4,
.36 mm of play in the plane and .3 between the sheets, plywood of .75 g/cm3, some faint ends of the lower cut lines (upright and right brace, upright and left beam). Where the loose parts lie at the start is ours.
What it asks for: a part goes in only along its own way and in the film's order, because its lower sheet slides under its neighbours' upper sheet (4 to 12 mm wide): no part can be dropped in from above. From the third part
on two or three toothed edges must meet at once, and what lies there already is held by nothing but the other hand and friction. THE PATH IS OURS, in the film's order: the left hand holds the bottom beam.
Checked: passes with the Franka arms (61.6 s), with 10 s rests in the air, before, half way, at the end and after each part, with 60 s holds, and shifted by .5 mm (by 1 mm not); 10 s in the closed jaws before every lift, all
five in one run, fails (the two turned parts then jam), one part at a time passes.
"""
import numpy as np

from engine.materials import loose

C = np.array([217., 71.])                                   # the middle of the finished truss, mm in its own frame (bottom beam's lower left corner = 0, 0): where the world has 0, 0
AT = dict(B=(75, 16.5), D=(104, 77.2), U1=(115, 126.1), V=(218.2, 77.5), R=(332, 77.2), U2=(295, 126.1))       # as in models/truss.py: a part's origin, where a hand takes it
AREA = dict(B=6275, D=6420, U1=5980, V=3747, R=7186, U2=5851)
NAMES = dict(B='bottom_beam', D='long_brace', U1='left_top_beam', V='upright', R='right_brace', U2='right_top_beam')
START = dict(B=(75-217, 16.5-71, 0), D=(-75, 135, 31), U1=(-105, 212, 5), V=(350, 235, 35), R=(300, 5, 50), U2=(163, 222, -9))      # mm, mm and degrees against its place in the truss
Q = lambda deg: [0, 0, float(np.sin(np.radians(deg/2))), float(np.cos(np.radians(deg/2)))]

scene = dict(
    title='Put the flat wooden truss together on the table: the toothed ends of its six parts pushed into each other until every joint is closed (no gap wider than 1 mm) and all six parts lie flat. The bottom beam lies in '
          'front; from its toothed right end the long brace goes up to the left, the short upright straight up and the other brace up to the right; the two top beams lie in one line across the upper ends of these three. '
          'Take both hands away',
    task='truss', hands=2, head=[0, -.5, .6], exposure=.5, clearance=.5,
    objects=[dict(name=NAMES[k], model=('truss', dict(part=k)), at=[START[k][0]/1e3, START[k][1]/1e3, .0001], quat=Q(START[k][2]), **loose('wood', round(AREA[k]*8e-3*.75e-3, 4))) for k in NAMES] + [
        dict(name='table', model='plywood_table', at=[0, 0, 0]),
        dict(name='room', model=('loft', dict(x0=-2.4, x1=2.2, y0=-2.6, y1=1.6, floor='grey', back='white', left='white')), at=[0, 0, -.76])],
    views=[dict(eye=(.06, -.40, .52), target=(.06, .05, 0), fov=58), dict(eye=(.0, .02, .50), target=(.0, .0201, 0), fov=50)])


JOINTS = [('D', 'B', 170, 20), ('U1', 'D', 30, 125), ('V', 'B', 205, 10), ('V', 'D', 185, 27), ('V', 'U1', 210, 128), ('R', 'B', 235, 8), ('R', 'V', 232, 25), ('U2', 'V', 226, 122), ('U2', 'R', 390, 122), ('U2', 'U1', 220, 140)]


def success(r):
    F = {k: r.frame(n) for k, n in NAMES.items()}

    def gap(a, b, x, y):                                     # how far apart the two parts have the point where they should meet, m; and the angle between them
        p, q = [F[k][0] @ np.array([(x-AT[k][0])/1e3, (y-AT[k][1])/1e3, .004])+F[k][1] for k in (a, b)]
        return np.linalg.norm(p-q) if F[a][0][:, 0] @ F[b][0][:, 0] > np.cos(np.radians(1.)) else 1.
    g = [gap(*j) for j in JOINTS]
    return dict(joints_closed=sum(x < .001 for x in g), all_closed=max(g) < .001, flat=all(R[2, 2] > np.cos(np.radians(.6)) and abs(t[2]) < .0007 for R, t in F.values()),
                still=max(r.speed(n) for n in NAMES.values()) < .02, released=r.released(*NAMES.values(), clearance=.01))
