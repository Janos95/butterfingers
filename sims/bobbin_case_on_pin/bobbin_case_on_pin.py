"""Source: https://www.youtube.com/watch?v=d9pBACJSFqQ | 146–164 s | Licence: CC BY

Put the loaded bobbin case onto the pin in the sewing machine, its finger up in the notch, and push it home until it clicks.

Recording: AnetaArtClasses Kids School of Art & Design, "How to Insert the Bottom Thread in a Singer Mechanical Sewing Machine", https://www.youtube.com/watch?v=d9pBACJSFqQ,
146 to 164 s, CC BY. World: x to the right, y into the machine, z from the desk.

The case is in the hand from the start, held by its open latch lever; open, the lever keeps the bobbin in and a small plate off the pin. Bore and pin lie behind the case all the way, the notch behind the jaws. Let go, the
lever springs shut and the plate clamps the pin; only where the pin has its groove does the plate drop in, and the case is caught. The jaws in front of the case meet the end of the pin 1.5 mm before that place, so the case
has to be let go and pushed home with closed jaws, beside the lever.

Measured in the film (1920 x 1080 at 146.5 and 162.5 s; ruler: case of class 15, 23 mm, about 197 pixels): pin 4.1, notch 3.6, finger 1.9, bay about 50 wide. Standard part: bobbin 20.5 x 11.5.
Assumed: bore of the case 4.46 (.18 of play all round), groove of the pin .36 deep, .8 long, way and force of the lever.
Left out: the thread. THE PATH IS OURS.
"""
import numpy as np

from engine.materials import loose


def latch():
    def rack(travel):
        return dict(mass=.00012, friction=.005, damping=.002,
                    gear=dict(source='case/lever',ratio=travel/(np.pi/2)))
    return dict(lever=dict(mass=.001,stiffness=.004,rest=0.,damping=.00015,friction=.00004),
                plate=rack(.00065),gate=rack(.0011))


def engaged(r):
    """Check that the edge of the plate is inside the pin groove."""
    rot, origin = r.frame('case')
    travel = r.angle('case/plate')
    x,y,z = r.local(origin+rot @ [.00184+travel,-.0032,0.], 'race')
    return bool(abs(y+.0017) < .00032 and .00166 < np.hypot(x,z) < .00202 and travel < .00002)


CASE, PIN = (-.040, -.090, .136), (0., 0., .125)        # where the case starts (middle of its closed end) and the pin

scene = dict(
    title='Seat the bobbin case on the pin in the sewing machine, with its finger up in the notch, latched, and its lever flat', task='bobbin_case_on_pin', holding=.0014, exposure=.6,
    objects=[
        dict(name='case', model='linked_bobbin_case', at=[*CASE], joints=latch(), **loose('metal', .013)),
        dict(name='bobbin', model='linked_spool', at=[CASE[0], CASE[1]+.0015, CASE[2]-.00023], **loose('metal', .004)),
        dict(name='race', model='linked_race', at=[*PIN]),
        dict(name='bench', model='bobbin_bench', at=[0, 0, .0819]),
        dict(name='light', model='bobbin_lamps', at=[0, 0, 0]),
    ],
    views=[dict(eye=(.21, -.26, .24), target=(-.005, -.03, .125), fov=38), dict(eye=(-.07, -.12, .17), target=(0, 0, .125), fov=40)],
)


def success(r):
    rot, p = r.frame('case')
    axis, tip = r.local(np.array([p, p+rot[:, 2]*.018]), 'race')
    spool = r.local(r.frame('bobbin')[1][None], 'case')[0]
    return dict(on_the_pin=bool(np.hypot(axis[0], axis[2]) < .0004), all_the_way_in=bool(.0011 < axis[1] < .0020), finger_in_the_notch=bool(abs(tip[0]) < .0012 and tip[2] > .017), bobbin_inside=bool(np.hypot(spool[0], spool[2]) < .0008
                and .0005 < spool[1] < .0025), caught=engaged(r), lever_flat=bool(r.angle('case/lever') < 4), still=r.speed('case') < .02, released=bool(r.distance('hand', 'case') > .03), in_mm=1e3*float(axis[1]))
