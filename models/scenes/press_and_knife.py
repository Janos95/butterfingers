"""Scenes of that several sims share: the laundry of DROID's TRI+52ca9b6a in December 2023, two machines side by side under a wire shelf."""
import numpy as np

from models.scenes.robot_views import arm, views
from engine.materials import loose

# The dryer's panel, in the frame of the machines (see Laundry): its front leans back, x = FOOT+SLOPE*z. Its three keys that move: y, z, radius; how far they stand out and go in.
SLOPE, FOOT = .367, .738
KEYS = dict(right=(.4090, .0830, .0075), left=(.4725, .0830, .0075), off=(.2992, .0790, .0080))
KEY_UP, KEY_IN = .0016, .0014
KEY = dict(mass=.003, friction=.02, damping=.4, mu=.3)


class Laundry:
    """Where the machines stand before the arm: `at` = the dryer's right side at the height of its top, yaw in degrees. Calling it turns a place on them (x to the wall, y to the left, z above) into the arm's frame."""

    def __init__(self, at, yaw):
        self.at, self.yaw = np.array(at, float), yaw

    def __call__(self, x, y, z=.0002):
        c, s = np.cos(np.radians(self.yaw)), np.sin(np.radians(self.yaw))
        return [round(float(v), 4) for v in (self.at[0]+c*x-s*y, self.at[1]+s*x+c*y, self.at[2]+z)]

    def fixed(self, keys=True):
        """Machines, shelf, room, the arm's stand. keys=False: the dryer's keys do not move (they count as things that can touch others)."""
        o, g = dict(at=self(0, 0, 0), yaw=self.yaw), -.92
        return [dict(name='machines', model=('laundry_machines', dict(ground=g, **({} if keys else dict(keys=False)))), **o, joints={k: dict(KEY) for k in KEYS if keys}), dict(name='shelf', model='white_wire_shelf', **o),
                dict(name='room', model=('narrow_laundry_room', dict(ground=g)), **o), dict(name='stand', model=('robot_stand', dict(ground=round(float(self.at[2])+g, 4))), at=[0, 0, 0])]


DIAL = (.4410, .1010)                                    # its middle on the panel: y, z


def ring(L, y, z, r=.011):
    """Points round a key or the dial, 3 mm before the panel: the outside camera has to see them (`marks`, tools/view.py)."""
    a, k = np.linspace(0, 2*np.pi, 9), 1/np.hypot(1, SLOPE)
    return [L(FOOT+SLOPE*(z+r*k*np.sin(t))-.003, y+r*np.cos(t), z+r*k*np.sin(t)) for t in a]


SHELF = .2972                                            # its upper side
PRESS = Laundry((0, -.378, .140), 3.8)                   # 7 December, 11:08


def press_scene(name, title):
    """The dryer's panel as it was on 7 December: salt, vinegar and a white shaker on the dryer, a basket of bottles on the washer."""
    L = PRESS
    return dict(
        title=title, task=name, exposure=.7, arm=dict(arm(), hand=('robotiq_hand', dict(grip=.001, full=True, points=.005))),
        objects=[
            dict(name='salt', model='crate_round_tin', at=L(.609, .592), yaw=120, **loose('paper', .60)),
            dict(name='vinegar', model='vinegar', at=L(.483, .574), yaw=-60, **loose('glass', .55)),
            dict(name='shaker', model=('crate_round_tin', dict(kind='shaker', r=.021, height=.082)), at=L(.357, .089), yaw=200, **loose('paper', .10)),
            dict(name='basket', model='bottle_basket', at=L(.5614, -.0885, .0042), yaw=L.yaw+73.+180),
            dict(name='folex', model=('crate_round_tin', dict(kind='folex', r=.040, height=.235)), at=L(.894, .526, SHELF), yaw=150),
            dict(name='jar', model=('crate_round_tin', dict(kind='jar', r=.048, height=.090)), at=L(.850, .080, SHELF), yaw=160),
            dict(name='filters', model=('print_box', dict(size=(.215, .110, .130), rgb=(214, 104, 20), kind='filter')), at=L(.90, -.27, SHELF), yaw=L.yaw-80),
            dict(name='sweet', model=('print_box', dict(size=(.170, .075, .125))), at=L(.335, -.265, .0042), yaw=L.yaw-62),
            dict(name='powder', model=('print_box', dict(size=(.200, .080, .260), rgb=(214, 88, 16), kind='powder')), at=L(.500, -.440, .0042), yaw=L.yaw-65),
            *L.fixed(),
        ],
        then=dict(seconds=.5, move=(0, 0, .02)), views=views(name), start_over='path start', marks=dict({k: ring(L, y, z) for k, (y, z, _) in KEYS.items()}, dial=ring(L, *DIAL, .015)),
        work=[[.3599, .0397, .3779], *[[*PRESS(.70, KEYS[k][0], .16)] for k in KEYS]])        # the first: where the recorded path begins (start_over)


def pressed_only(r, name):
    """This key went in by a third of its way or more (the panel stops a finger that comes at a slant after half of it), no other by more than that at any time, it is out again and the things on the machines still stand."""
    way = {k: -1e3*np.array([r.angle(f'machines/{k}', i) for i in range(len(r.states))]) for k in KEYS}
    other = max(way[k].max() for k in KEYS if k != name)
    return dict(pressed=way[name].max() > 333*KEY_IN, no_other=other < 333*KEY_IN, let_go=way[name][-1] < 333*KEY_IN, others_stand=all(r.tilt(n) < 15 for n in ('salt', 'vinegar', 'shaker')), deepest_mm=way[name].max(), other_mm=other)


KNIFE = Laundry((-.012, -.252, .0608), 0)                 # 11 December, 11:36


def knife_scene(name, title):
    """The same machines on 11 December: a green knife on a pot holder on the dryer, an orange one on the shelf between the salt and a pink carton."""
    L, (x, y, z) = KNIFE, (.4435, -.1210, .0632)
    tin, box = 'crate_round_tin', 'print_box'
    at = lambda a, b, c=.0002: [a, b, round(L.at[2]+c, 4)]                                  # places as measured, height over the machines
    return dict(
        title=title, task=name, exposure=.7, arm=dict(arm(), hand=('robotiq_hand', dict(grip=.0118, full=True, points=.005))),
        objects=[
            dict(name='knife', model='toy_knife', at=at(x, y, .0089), yaw=43.4, **loose('plastic', .020)),
            dict(name='orange_knife', model=('toy_knife', dict(rgb=(.80, .16, .02))), at=at(.9242, -.0453, SHELF), yaw=110.8, **loose('plastic', .020)),
            dict(name='pot_holder', model='dark_pot_holder', at=at(.5040, -.0560), yaw=-20., **loose('cloth', .035)),
            dict(name='salt', model=tin, at=at(.872, .238, SHELF), yaw=100, **loose('paper', .60)),
            dict(name='sweet', model=(box, dict(size=(.125, .052, .135))), at=at(.846, -.066, SHELF), yaw=-17., **loose('paper', .16)),
            dict(name='folex', model=(tin, dict(kind='folex', r=.040, height=.235)), at=at(.850, .352, SHELF), yaw=150),
            dict(name='jar', model=(tin, dict(kind='jar', r=.048, height=.090)), at=at(.880, -.245, SHELF), yaw=160),
            dict(name='tube', model=(tin, dict(kind='shaker', r=.021, height=.082)), at=at(.870, -.335, SHELF), yaw=200),
            dict(name='black', model=(tin, dict(kind='black', r=.022, height=.084)), at=at(.835, -.400, SHELF), yaw=20),
            dict(name='filters', model=(box, dict(size=(.215, .110, .130), rgb=(214, 104, 20), kind='filter')), at=at(.950, -.525, SHELF), yaw=-75.),
            dict(name='basket', model='bottle_basket', at=at(.530, -.450, .0042), yaw=193.),
            dict(name='blue_box', model=(box, dict(size=(.260, .120, .240), rgb=(20, 90, 190), kind='blue')), at=at(.620, -.860, .0042), yaw=-60.),
            *L.fixed(keys=False),
        ],
        then=dict(seconds=.8, move=(0, 0, 0)), views=views(name))
