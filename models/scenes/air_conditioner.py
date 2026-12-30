"""Scenes of that several sims share."""
import numpy as np

from models.scenes.robot_views import arm, views
from engine.materials import loose

# ---- the air conditioner with its row of buttons (aircon_*)
AC, AC_YAW, GROUND = (.5290, .1962, .0322), -77.2, -.78  # middle of the button panel, measured; the floor is a guess
ROOM_YAW = -20.
CAPS = dict(red=-.1290, clean=-.1045, white=-.0790, mode=-.0525, up=.0535, down=.0780, timer=.1030, saver=.1290)          # as in models/air_conditioner_room.py
SPRING = dict(mass=.004, friction=.02, damping=.4, mu=.25)


def in_room(x, y, z=0.):
    a = np.radians(ROOM_YAW)
    return [round(float(np.cos(a)*x-np.sin(a)*y), 4), round(float(np.sin(a)*x+np.cos(a)*y), 4), z]


def cap_at(n):
    a = np.radians(AC_YAW)
    return np.array([AC[0]+np.cos(a)*CAPS[n], AC[1]+np.sin(a)*CAPS[n], AC[2]])


def aircon_scene(name, title):
    return dict(
        title=title, task=name, exposure=.6, arm=dict(arm(), hand=('robotiq_hand', dict(grip=.001, full=True, points=.005))),
        objects=[
            dict(name='aircon', model=('aircon', dict(height=round(AC[2]-GROUND, 4))), at=[AC[0], AC[1], GROUND+.0001], yaw=AC_YAW, joints={b: dict(SPRING) for b in CAPS}),
            dict(name='table', model='lamp_table', at=in_room(1.055, .870), yaw=ROOM_YAW),
            dict(name='chair', model='armchair', at=in_room(.16, 1.06), yaw=ROOM_YAW+8),
            dict(name='hose', model='hose', at=[.818, .150, -.42]),
            dict(name='room', model='air_living_room', at=[0, 0, 0], yaw=ROOM_YAW),
            dict(name='stand', model=('robot_stand', dict(ground=GROUND)), at=[0, 0, 0]),
        ],
        then=dict(seconds=.5, move=(0, 0, .02)), views=views(name),
        work=[[*cap_at(b)[:2].round(4).tolist(), round(AC[2]+.01, 4)] for b in ('red', 'white', 'mode')])      # all wait at the same place, seen by the same camera


def cap_pressed(r, name):
    """This button went in by 1.1 of its 1.6 mm or more, no other by more than .7 mm at any time."""
    way = {b: -1e3*np.array([r.angle(f'aircon/{b}', i) for i in range(len(r.states))]) for b in CAPS}
    other = max(way[b].max() for b in CAPS if b != name)
    return dict(pressed=way[name].max() > 1.1, no_other=other < .7, deepest_mm=way[name].max(), still_in_mm=way[name][-1], other_mm=other)


# ---- the coffee machine with two knobs and two buttons in one row (coffee_*)
CM_YAW, COUNTER = -72.8, .070
_c, _s = np.cos(np.radians(CM_YAW)), np.sin(np.radians(CM_YAW))
ALONG, OUT = np.array([_c, _s]), np.array([_s, -_c])      # to the right as seen from the machine's front; out of its panel
CM_KNOBS, CM_PUSH, CM_ROW = dict(left_knob=-.0425, right_knob=.0425), dict(left_button=-.0115, right_button=.0120), .2625


def coffee_scene(name, title, at):
    """`at`: the panel's middle. The hand waits at the same place for both buttons."""
    turns = dict(mass=.012, friction=.030, damping=.002, mu=.6)
    return dict(
        title=title, task=name, exposure=1.2, arm=dict(arm(), hand=('robotiq_hand', dict(grip=.001, full=True, points=.005))),
        objects=[
            dict(name='machine', model=('steel_coffee_maker', dict(button_rgb=(.035, .12, .24))), at=[*np.round(at, 4).tolist(), COUNTER+.0001], yaw=CM_YAW, joints={**{k: dict(turns) for k in CM_KNOBS}, **{b: dict(SPRING) for b in CM_PUSH}}),
            dict(name='yellow_cup', model='air_cup', at=[.587, -.160, COUNTER+.0002], **loose('plastic', .045)),
            dict(name='pink_cup', model=('air_cup', dict(rgb=(.70, .03, .24))), at=[.628, -.249, COUNTER+.0002], **loose('plastic', .045)),
            dict(name='bowls', model='two_bowls', at=[.700, -.158, COUNTER+.0002]),
            dict(name='plate', model=('yellow_plate', dict(r=.122, flat=.090, height=.017, rgb=(.22, .025, .46))), at=[.725, -.440, COUNTER+.0002]),
            dict(name='room', model='stone_counter', at=[0, 0, COUNTER]),
            dict(name='stand', model=('robot_stand', dict(ground=COUNTER-.87)), at=[0, 0, 0]),
        ],
        then=dict(seconds=.5, move=(0, 0, 0)), views=views(name),
        work=[[*(np.array(at)+ALONG*x+OUT*.02).round(4).tolist(), COUNTER+CM_ROW] for x in CM_PUSH.values()])


def coffee_state(r):
    """Way of every knob (degrees, + to the left) since the start, and the farthest each button went in (mm) with where it ends."""
    n = len(r.states)
    knobs = {k: r.angle(f'machine/{k}')-r.angle(f'machine/{k}', 0) for k in CM_KNOBS}
    push = {b: -1e3*np.array([r.angle(f'machine/{b}', i) for i in range(n)]) for b in CM_PUSH}
    return knobs, push


def button_in(name):
    """This button went in by two thirds of its way or more, the other one by less than 1.2 mm at any time, it is out again and no knob is turned by 8 degrees."""
    def rule(r):
        knobs, push = coffee_state(r)
        way = push.pop(name)
        other = max(w.max() for w in push.values())
        return dict(pressed=way.max() > 1.9, no_other=other < 1.2, knobs_stay=max(abs(q) for q in knobs.values()) < 8, deepest_mm=way.max(), still_in_mm=way[-1], other_mm=other, knob_deg=max(knobs.values(), key=abs))
    return rule
