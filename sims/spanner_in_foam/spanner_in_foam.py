"""Source: https://huggingface.co/datasets/neocambrian-ai/Neocambrian-UMI-1000 (dataset) | 42–54 s | Licence: CC BY-NC 4.0

The big spanner into its cut-out in a foam mat.

Recording: Neocambrian-UMI-1000 episode 11875, left hand, 42 to 54 s (CC BY-NC 4.0: NON-COMMERCIAL). A gripper lays the spanner over the cut, lets go and pushes it in with closed jaws, first at the far head, then at the
near one. Our single Franka starts holding the shaft and presses with both fingertips spaced along it.
Recorded left hand only, 45.5–48.5 s. With a flat initial tool it was already
11 mm right of the slot at 46 s. Grip registration and width calibration uncertain.
The continuous rounded shoulder visible at the wrist is modelled with the shaft's 1.6 mm edge radius.

Sizes: the spanner is taken as the usual 24 x 27 of DIN 3110 (247 long, heads 52 and 57), which fits the pictures (240 to 250, +-4 %); mat 340 x 290 x 24. The cut follows the spanner, with a post of foam in each jaw.
Guesses that matter: the foam wall is .3 mm nearer than the steel all round (the film: before the push it lies askew on top, after it, it stays: so 0 to 1.5 mm), foam of 45 kg/m3 and .4 MPa, friction .5, depth 10 mm.
The wall is a shear-compliant Winkler layer, 12 mm wide, bonded to the mat outside. STAND-INS: the rest of the mat, its floor and the posts in the jaws (1.2 mm of play) are stiff; the other tools are fixed.
"""
import numpy as np

from engine.materials import loose

SHAFT = .012                                              # half its width
HEADS = [(.0935, .0285, .027, -15.), (-.0985, .0260, .024, -15.)]        # y of the middle, radius, jaw, turned by
THICK, DEPTH, WALL, TIGHT = .024, .010, .012, .0003       # mat, pocket, width of the elastic wall, how much nearer it is than the steel


def contour(grow, fine=None):
    """Outline of the spanner without its jaws, counterclockwise, moved outwards by `grow`: two discs and the shaft, necks as on the steel. Points at the same places round it for every `grow`."""
    out = []; right = []
    for k, (y, r, _, _) in enumerate(HEADS):
        s = 1 if y > 0 else -1
        # Match the actual shaft shoulder where it intersects the circular head.
        # The end of the neck blank lies inside the disc, not on the steel edge.
        v = np.array([SHAFT, -1.25*r])
        d = np.array([.80*r, -.55*r])-v
        cross = v + d*min(np.roots([d@d, 2*v@d, v@v-r*r]))
        a0 = np.arctan2(cross[1], cross[0])
        right.append([(SHAFT, y-s*r*1.25)]+[(r*np.cos(a), y+s*r*np.sin(a)) for a in np.linspace(a0, np.pi/2, 11)])
    low, high = right[1], right[0]
    side = low[::-1]+[(SHAFT, q) for q in np.linspace(low[0][1], high[0][1], 9)[1:-1]]+high          # from the lowest point up the right side to the highest
    p = np.array(side+[(-x, y) for x, y in side[1:-1][::-1]])
    e = np.roll(p, -1, 0)-p; n = np.c_[e[:, 1], -e[:, 0]]/np.linalg.norm(e, axis=1)[:, None]; m = n+np.roll(n, 1, 0); m /= np.linalg.norm(m, axis=1)[:, None]
    return p+m*(grow/(m*n).sum(1))[:, None]


def wall(rows=3):
    """The elastic wall: points, cells and the points that are bonded."""
    from engine.solids import sleeve
    a, b = contour(-TIGHT), contour(WALL); z = np.linspace(.0003, DEPTH, rows); p, cells = sleeve([(h, 1., 2.) for h in z], len(a))
    q = p.reshape(2, len(a), rows, 3).copy(); q[0, :, :, :2] = a[:, None]; q[1, :, :, :2] = b[:, None]
    return q.reshape(-1, 3), cells, np.arange(len(p)//2, len(p))


FOAM = dict(young=4e5, nu=0., density=45, mu=.5, penalty=4e9)
points, cells, bonded = wall()
scene = dict(
    title='Leave the large silver spanner flat at the bottom of its cutout in the grey foam mat, with both ends seated and the gripper clear.', task='spanner_in_foam', exposure=.8, holding=.024,
    physics=dict(substeps=20, searches=10),  # the coarser step folded a wall cell on the Franka path
    objects=[
        dict(name='spanner', model='foam_spanner', at=[0, 0, THICK+.16], **loose('metal', .34)),
        dict(name='mat', model='dark_foam_mat', at=[0, 0, .0002]),
        dict(name='table', model='white_lab_table', at=[0, 0, 0]),
    ],
    sheets=[dict(name='wall', stuff='actuator_wall_foam', material=FOAM, bricks=(points, cells), at=(0, 0, .0002+THICK-DEPTH), pins=bonded, foundation=True, colour=(.085, .085, .09))],
    views=[dict(eye=(.02, -.52, .42), target=(0, .02, .04), fov=45), dict(eye=(.50, -.22, .32), target=(0, 0, .04), fov=45)],
)


def success(r):
    p = r.points('spanner')
    floor = THICK-DEPTH+.0002
    near = np.linalg.norm(p-r.frame('hand')[1], axis=1).min()
    R, centre = r.frame('spanner')
    up = centre[2]-floor
    ends = up + R[2,1]*np.array([head[0] for head in HEADS])
    c, q = contour(.0008), p[:, :2]
    from matplotlib.path import Path
    return dict(in_the_cut=bool(Path(c).contains_points(q).all()), on_the_bottom=bool(np.max(abs(ends)) < .0015), level=bool(r.tilt('spanner') < 1.), still=bool(r.speed('spanner') < .01), released=bool(near > .02), high_mm=1e3*float(up), tilt_deg=float(r.tilt('spanner')))
