"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/TRI/success/2023-12-04/Mon_Dec__4_11%3A04%3A20_2023/recordings/MP4/28451778.mp4 | 0.8–3.4 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

DROID raw 1.0.1, TRI+52ca9b6a+2023-12-04-11h-04m-20s, 0.8-3.4 s, CC BY 4.0. A robot takes the upper cards of the pile at one long edge: one finger tip stands on the
card and draws it against the other, which stands beside its edge on the cards below; the card arches up between them, is pinched, turned over and laid on the ten.
Places in mm: the outside picture rectified with a card of 63 x 88 mm. There the film says two cards come off in one pinch, the task asks for one or more.
Stand-ins: own drawings on the cards; the lower part of the pile (four cards on each other) is one board that stays where it is; the box of seeds, the wrapper and the chair are left out.
Guessed: friction of varnished cards .25, how they bend, how many cards the pile has (seven)."""
import numpy as np
from models.card_faces import faces

PILE = np.array([.098, -.022])                           # middle of the pile
SHEETS = [('nine', .0015, .0010, 15), ('heart', -.0070, .0010, -6), ('king', -.0080, .0000, -7)]      # from below: name, from the middle of the pile (m), yaw
H = .00015


def _sheet(i):
    n, x, y, a = SHEETS[i]
    return dict(name=n, stuff='card', size=(.088, .063), grid=.0105, at=(PILE[0]+x, PILE[1]+y, .0012+H*(1.03+2.04*i)), yaw=np.radians(90+a), rough=.45, faces=faces(n))


def _single(name, face, x, y, a, up=False):
    sides = faces(face); sides = (sides[1][:, ::-1].copy(), sides[0][:, ::-1].copy(), sides[2]) if up else sides
    return dict(name=name, stuff='card', size=(.088, .063), grid=.0105, at=(x, y, H*1.03), yaw=np.radians(90+a), rough=.45, faces=sides)


scene = dict(task='turn_onto_ten', title='Take a card from the top of the face-down pile, turn it over and lay it face up on the ten of spades, so that it covers the middle of the ten. Let go of it.',
             sheets=[*[_sheet(i) for i in range(3)], _single('ten', 'ten', -.123, -.056, -21, True), _single('left', 'two', -.080, .074, 24), _single('single', 'six', .002, .006, 0)],
             objects=[dict(name='pile', model=('playing_card', dict(kind='back', n=4)), at=[*PILE, 0], yaw=17, mu=.25),
                      dict(name='table', model='card_table', at=[0, 0, 0]), dict(name='room', model='room', at=[0, 0, 0])],
             views=[dict(eye=(.10, -.46, .40), target=(0, -.02, .02), fov=48), dict(eye=(-.32, -.35, .29), target=(0, 0, .02), fov=49)])


def facing(c):
    """Share of a card's triangles whose first upper side still looks up."""
    t = c.p[c.tri]
    return (np.cross(t[:, 1]-t[:, 0], t[:, 2]-t[:, 0])[:, 2] > 0).mean()


def success(r):
    ten = r.sheet('ten'); middle = ten.p.mean(0)[:2]
    def lies(n):
        c = r.sheet(n)
        return bool(facing(c) < .2 and np.linalg.norm(c.p[c.tri].mean(1)[:, :2]-middle, axis=1).min() < .007 and c.p[:, 2].min() < .004 and c.let_go() and c.still() < .003)
    return dict(turned_on_ten=any(lies(n) for n, *_ in SHEETS), ten_face_up=bool(facing(ten) > .8))


def turned(lean, yaw):
    """The hand with its jaws across the card (yaw, degrees), then leant so that its palm goes to the side of the upper finger."""
    a, b = np.radians([yaw, lean]); c, s = np.cos(a), np.sin(a); C, S = np.cos(b), np.sin(b)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]) @ np.array([[C, 0, S], [0, 1, 0], [-S, 0, C]])


def demo(reach=.040, press=.0015, beside=.0008, tilt=-1.5, close=1.2, rise=0., lean=75., low=.088, along=0., edge=-.014, touch=.088, over=0., side=0., lean0=75., slow=1., down=.8, spare=.8):
    """reach: how far from the card's edge the upper finger stands; press: how far the hand aims below the cards; beside: air between the other finger and the edge; rise: how far the hand gives way upwards while closing;
    edge, touch: where the hand sets the card's free edge on the ten, from its middle, and how high it is then; over: how far it goes back from there, down to `low`, so that the card comes to lie on its back; lean: the hand's slant then."""
    from tools.run import path
    n, x, y, yaw = SHEETS[-1]
    c = np.array([PILE[0]+x, PILE[1]+y, 0]); a = np.radians(yaw); u, v = np.array([np.cos(a), np.sin(a), 0]), np.array([-np.sin(a), np.cos(a), 0])
    top = .0012+.0009
    gap = reach+beside
    p = c+u*(-.0315-beside+gap/2)+v*along
    K, t = [], [0.]
    def go(dt, q, R, g): t[0] += dt*slow; K.append((t[0], np.asarray(q, float), R, g))
    D = turned(tilt, yaw)
    up = lambda z: p+[0, 0, top+.0089+z]
    go(0, [.02, .0, .22], turned(0, yaw), .06)
    go(1.2, up(.06), D, gap); go(.7, up(.004), D, gap); go(down, up(-press), D, gap); go(.3, up(-press), D, gap)
    go(close, up(-press+rise), D, 0.); go(.4, up(-press+rise), D, 0.)
    go(1.0, up(.11), D, 0.)
    L0, L = turned(lean0, yaw-14), turned(lean, yaw-14)
    ten = np.array([-.123, -.056, 0]); q = lambda x, z: ten+[x, side, z]
    go(1.4, q(edge, .14), L0, 0.); go(1.0, q(edge, touch+.01), L0, 0.); go(.4, q(edge, touch), L0, 0.)
    go(1.0, q(edge+over, low), L, 0.); go(.3, q(edge+over, low), L, 0.)
    go(.6, q(edge+over, low), L, .015); go(1.0, q(edge+over, low)+.10*L[:, 2], L, .02); go(.7, [.02, 0, .24], turned(0, yaw), .05); go(spare, [.02, 0, .24], turned(0, yaw), .05)
    return path(K)
