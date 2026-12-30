"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/TRI/success/2023-10-26/Thu_Oct_26_13%3A53%3A17_2023/recordings/MP4/28451778.mp4 | 0–3.4 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Take the blue spray bottle at the end of a dark chest and set it down at the other end, past a wooden hanger. Recording: DROID TRI+52ca9b6a+2023-10-26-13h-53m-17s (14 s, a person teleoperates a Franka,
CC-BY 4.0).

What happens: the jaws go down beside the trigger head and close on the red collar under it (5.5 s, measured 35 mm), lift the bottle, turn it by 83 degrees on the way, carry it 54 cm along the front of a
shoe rack and set it down past the hanger that hangs from the rack (13 s). In the sim it comes to rest 11 mm from where the clicks have it. On the way
it swings between the jaws, up to 33 degrees where it brushes the hanger's shoulder (9.9 s), which is fixed here and gives way in the video.

Measured in both room cameras: the rack (that of sneaker_to_top_shelf, 13 clicks, 1 to 8 px, two on the feet 15 px), and with it the slope of the chest's top; edges and corners of the top; the bottle's place,
its steps (collar, shoulder, head, nozzle) and the direction of the nozzle; heels and toes of the shoes, the hanger's ends, pen. Both cameras FINE (0.69 and 0.75).
The Franka's path is ours, not the recorded one: along that its wide palm comes down on the trigger head. It holds the bottle by the head itself (25 mm), leans 39 degrees, draws it out
along the fingers and brings it in the same way, to the same place.
Guesses: weight of the bottle (.36 kg, half full), the lower edge of its head (17 mm thick, else the jaws would not go past it slantwise), the room beyond the walls the cameras see. The clear bottle on the
rack is drawn pale and solid. Fixed: all that is on the rack, the hanger too. Left out: the cable of the camera on the arm, the small things on the floor.
"""
import numpy as np

from models.scenes.robot_views import arm, views
from engine.materials import loose
from engine.success import settled

FOOT, YAW, ACROSS, ALONG = (.6390, -.3610, .0404), 4.06, .0279, -.0113       # the rack: foot of its first post, direction, slope of the chest's top


def _turn(yaw=0., nose=0.):
    a = np.radians(YAW)
    x, y = np.array([np.cos(a), np.sin(a), ACROSS]), np.array([-np.sin(a), np.cos(a), ALONG])
    x /= np.linalg.norm(x)
    y -= x*(x @ y)
    y /= np.linalg.norm(y)
    b = np.radians(yaw)
    m, c, s = np.stack([np.cos(b)*x+np.sin(b)*y, np.cos(b)*y-np.sin(b)*x, np.cross(x, y)], 1), np.cos(np.radians(nose)), np.sin(np.radians(nose))
    return m @ [[c, 0, s], [0, 1, 0], [-s, 0, c]]


R = _turn()


def on(u, v, h=0.):
    """A place given in the rack's frame: u from the front of the chest to the back, v along it, away from the end where the bottle starts."""
    return [round(float(q), 4) for q in np.array(FOOT)+R @ (u, v, h)]


def quat(yaw=0., nose=0.):
    m = _turn(yaw, nose)
    w = np.sqrt(1+np.trace(m))/2
    return [round(float(q), 5) for q in ((m[2, 1]-m[1, 2])/4/w, (m[0, 2]-m[2, 0])/4/w, (m[1, 0]-m[0, 1])/4/w, w)]


LOW, HIGH, HANGER = .1528, .3228, .589                    # a shoe on the lower and on the upper wires; where the hanger hangs
navy = lambda side: ('sneaker', dict(side=side, pair='navy'))
scene = dict(
    title='Take the blue spray bottle and set it down at the other end of the dark chest, past the wooden hanger', task='stain_spray_past_hanger', exposure=1.0,
    arm=dict(arm(), hand=('robotiq_hand', dict(grip=.033, full=True, points=.005))), then=dict(seconds=1.2, move=(0, 0, 0)),
    objects=[
        dict(name='bottle', model='stain_spray', at=on(-.1098, .2501, .0002), quat=quat(-1.), **loose('plastic', .36)),
        dict(name='rack', model='black_shoe_rack', at=on(0, 0), quat=quat()),
        dict(name='shoe_up', model=navy(1), at=on(.225, .515, HIGH), quat=quat(198.)),
        dict(name='shoe_low', model=navy(-1), at=on(-.055, .400, LOW), quat=quat(3., 1.73)),
        dict(name='things', model='shoe_rack_things', at=on(0, 0), quat=quat()),
        dict(name='chest', model='dark_chest', at=on(0, 0, -.0002), quat=quat()),
        dict(name='room', model='chest_bedroom', at=[FOOT[0], FOOT[1], .035], yaw=YAW),
        dict(name='stand', model=('robot_stand', dict(ground=-.760)), at=[0, 0, 0]),
    ],
    views=views('stain_spray_past_hanger'),
)


def success(r):
    p = (r.points('bottle')-FOOT) @ R                      # in the rack's frame
    mid, low = p.mean(0), 1e3*p[:, 2].min()
    hand = np.linalg.norm(r.points('bottle')-r.frame('hand')[1], axis=1).min()
    return dict(past_the_hanger=bool(HANGER+.07 < mid[1] < .857 and -.152 < mid[0] < .33), on_the_chest=-4 < low < 6, rests=settled(r, 'bottle'), put_down=r.falls('bottle') < 1.3, still=r.speed('bottle') < .03, released=hand > .05,
                along_mm=1e3*mid[1], across_mm=1e3*mid[0], low_mm=low, tilt=r.tilt('bottle'), falls=r.falls('bottle'), hand_mm=1e3*hand)
