"""Source: https://archive.org/details/Scam_School_67 | 305.5–324.5 s | Licence: CC BY-NC-SA 3.0

Balance eleven loose nails on the head of one. Revision3, Scam School 67, 305.5 to 324.5 s, CC BY-NC-SA 3.0 (non-commercial, share alike), https://archive.org/details/Scam_School_67 ; one hand.

In the film: 305.5 s one nail lies on the table, nine lie across it with their heads to alternating sides; 306.5 to 308 s the last nail is laid on top between the heads; 308.6 to 309.4 s both long nails are pinched together and lifted, the
nine swing down and lock; 310 to 314 s the bundle is set on the head of an upright nail and let go; 317 to 324.5 s it stands. The film cuts between the lift and the setting down.

Measured in the close-ups at 305.5 and 317 s with the nail itself as the ruler: nails 76 mm long (three inches, by the box of playing cards), 3.3 mm thick, head 7.6 mm; nine cross nails 6 mm apart, the first 8.6 mm from the lower nail's point;
their heads 10 mm beside it; the top nail points the other way and is shifted by 5 mm. Weight from the volume, friction .4 as for other tools.
Different from the film: the upright nail stands in a wooden block, not in the box of cards, which a finger steadied there. The last nail is in the jaws at the start, by its pointed end.

One pinch for two nails: 15 mm of the lower nail are free between the last cross nail and its own head, and the nine pry the two long nails apart as soon as they hang (1.7 N down on one, 1.2 N up on the other). The jaws hold the
lower one only if they lean by about 55 degrees and its head bears against the fingers; else it turns, the far ends gape by more than a head and the nine slip out.
physics: with the usual 4 rounds the balanced bundle trembled at 20 mm/s for ever and lost nails; with 16, or with four times as many steps, it hangs still (2 to 6 mm/s) and 8 of 8 paths end well instead of 1 in 4.
"""
import numpy as np

from engine.compile import mat_quat
from engine.materials import loose

X0, Y = -.115, .0                                        # point of the lower nail
POST = np.array([.10, .12, .091])                        # top of the upright nail
SLOPE = (.0038-.00165)/.0704                             # the lower nail lies on its head's rim and on the start of its taper
FIRST, STEP, HEAD = .0086, .00605, .0105                 # first cross nail along the lower one, distance between them, heads beside it
LIFT = .080                                              # how high the last nail is held at the start
rail = lambda s: .00165+(s-.0046)*SLOPE                  # height of the lower nail's middle


def nail(name, p, axis):
    z = np.array(axis, float)
    z /= np.linalg.norm(z)
    x = np.cross([0, 0, 1], z)
    x /= np.linalg.norm(x)
    return dict(name=name, model='nail', at=[float(v) for v in p], quat=[float(v) for v in mat_quat(np.column_stack([x, np.cross(z, x), z]))], **loose('metal', .005))


objects = [nail('rail', [X0, Y, rail(0)], [1, 0, SLOPE]), nail('cap', [X0+.0805, Y, rail(.0805)+.00665+LIFT], [-1, 0, -SLOPE])]
for i in range(9):
    side, s, far = (-1)**i, FIRST+STEP*i, .0744-HEAD
    slope = (rail(s)+.00331-.00165)/(far-.0046)
    objects.append(nail(f'cross{i}', [X0+s, Y+side*far, .00167-.0046*slope], [0, -side, slope]))
objects += [dict(name='post', model='nail', at=[*POST[:2].tolist(), .015]), dict(name='table', model='balance_table', at=[float(POST[0]-.118), float(POST[1]-.106), 0])]

scene = dict(title='Lay the last nail along the top between the heads of the crossed nails, and balance the whole bundle, all eleven nails, on the head of the upright nail',
             task='balance_ten_nails', holding=.0033, physics=dict(iterations=16), objects=objects, views=[dict(eye=(.20, -.42, .32), target=(.01, .04, .04), fov=42)])


def success(r):
    """The lower nail lies across the post's head; the nine still hang between the two long nails; nothing else carries them."""
    names = [o['name'] for o in objects[:11]]
    foot = r.local(POST, 'rail')
    tips = np.array([r.local(r.frame(n)[1], 'rail') for n in names[2:]])
    heads = np.array([r.local(r.frame(n)[1]+.075*r.frame(n)[0][:, 2], 'rail') for n in names[2:]])
    return dict(on_the_head=np.linalg.norm(foot[:2]) < .004 and .004 < foot[2] < .074, cap_across=abs(r.frame('cap')[0][:, 2] @ r.frame('rail')[0][:, 2]) > .95 and np.linalg.norm(r.local(POST, 'cap')[:2]) < .024,
                hanging=np.all(tips[:, 0]*heads[:, 0]+tips[:, 1]*heads[:, 1] < 0) and np.max(np.linalg.norm(heads[:, :2], axis=1)) < .03, unsupported=all(r.points(n)[:, 2].min() > .0255 for n in names),
                still=all(r.speed(n, 1.) < .03 for n in names), released=all(np.linalg.norm(r.points(n, 'hand'), axis=1).min() > .01 for n in names),
                lowest_mm=1e3*min(r.points(n)[:, 2].min() for n in names), off_mm=1e3*float(np.linalg.norm(foot[:2])))
