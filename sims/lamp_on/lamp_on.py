"""Source: https://huggingface.co/datasets/simple-world-lab/HiFi-UMI-2K/resolve/main/chunk-0384/part-0000/videos/observation.images.head_main/chunk-000/file-000.mp4#t=10167.280,10176.920 | 10167.280–10176.920 s | Licence: CC BY 4.0

Turn on a lamp by the rocker switch in its cord. Recording: hifi2_turn_on_the_light.

The closed finger tips press the end of the rocker that stands out, from 3.0 to 3.9 s; the lowest point of the path gives the switch's height over the table.
The glove camera shows how the switch lies near the front edge, the lamp and the flowers. The housing is fixed to the table; the lamp cannot light up here."""
import numpy as np

from math import cos, radians, sin

YAW, AT = 107., (.055, .2945)


def spot(x, y, z=0):
    """A place seen from the switch: x along its cord towards the lamp."""
    a = radians(YAW)
    return AT[0]+x*cos(a)-y*sin(a), AT[1]+x*sin(a)+y*cos(a), z


R = .0026
line = [spot(.040, 0, .0070), spot(.050, 0, .0045), spot(.070, -.004, R), (.040, .395, R), (.022, .450, R), (.045, .520, R), (.035, .580, R), (.012, .640, R), (.010, .665, R+.001)]
tail = [spot(-.040, 0, .0070), spot(-.052, 0, .0045), (.078, .222, .0045), (.0795, .2050, .0010), (.0805, .2010, -.010), (.081, .2005, -.030), (.083, .2005, -.20), (.10, .2030, -.45), (.14, .24, -.70), (.30, .40, -.735)]
scene = dict(
    title='Turn on the lamp: press down the raised end of the rocker switch in its cord', task='hifi2_turn_on_the_light', exposure=1.2,
    objects=[
        dict(name='switch', model='rocker_switch', at=[*AT, 0], yaw=YAW, joints={'rocker': dict(mass=.004, damping=.0008, friction=.006, mu=.5)}),
        dict(name='cord', model=('cord', dict(points=tuple(line), rgb=(.09, .06, .04))), at=[0, 0, 0]),
        dict(name='plug_cord', model=('cord', dict(points=tuple(tail), rgb=(.09, .06, .04))), at=[0, 0, 0]),
        dict(name='lamp', model='drum_lamp', at=[.004, .715, 0], yaw=20),
        dict(name='flowers', model='sunflower_pot', at=[-.27, .80, 0], yaw=-15),
        dict(name='table', model='maple_table', at=[-.60, .245, 0], yaw=-3),
        dict(name='room', model=('loft', dict(x0=-3.0, x1=1.25, y0=-2.6, y1=1.13, h=2.9, floor='planks', back='white', left='white')), at=[0, 0, -.74], yaw=-3),
    ],
    views=[dict(eye=(.52, -.28, .50), target=(.02, .42, .06), fov=52), dict(eye=(.30, .02, .24), target=(.04, .33, .02), fov=50)],
)


def success(r):
    q = r.angle('switch/rocker')                         # from 12.5 to -12.5 degrees. A real one snaps over behind the middle; this one stays where it is left
    return dict(hand_clear=np.linalg.norm(r.points('switch/rocker')-r.frame('hand')[1], axis=1).min() > .05,
                started_off=r.angle('switch/rocker', 0) > 10, on=q < -6, still=abs(q-r.angle('switch/rocker', -50)) < .5, released=r.distance('hand', 'switch/rocker') > .10, rocker_deg=q)
