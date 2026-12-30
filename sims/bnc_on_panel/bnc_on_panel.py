"""Source: https://huggingface.co/datasets/robot-lev/reassemble (dataset) | 71.8–102 s | Licence: CC BY 4.0

A BNC plug onto its jack: REASSEMBLE, episode 9, 71.8-102 s (CC BY 4.0). Jack, slot, washer and the turn of the lugs are measured.
STAND-IN: the plug has no spring fingers, so nothing drags while it slides on (twelve edges guide it instead), and its middle pin is thinner; push, turn, notch and pull are those of the real one. Where it stands at first and the neighbours are estimated from the wrist film.
It fails when the nut only sits on the lugs, when it is turned but not up to the notch, or when it is turned the wrong way: all of that looks nearly the same, the nut stands .3 mm to 2 mm higher."""
import numpy as np
from engine.materials import loose

LUGS, REF = -60.5, .0046                                 # which way the jack is turned (its lugs then take the slots of a plug turned by 29.5 degrees); the jack's reference plane over the plate
PLUG = dict(washer=dict(mass=.002, stiffness=11000., rest=0., damping=1., friction=.1, mu=.2), nut=dict(mass=.008, friction=.002, damping=1e-5, mu=.6))

scene = dict(
    title='Put the loose silver BNC plug on the jack, turn its collar until it locks, and let go.', task='bnc_on_panel', exposure=.54,
    objects=[
        dict(name='jack', model='panel_bnc_jack', at=[0, 0, 0], yaw=LUGS, friction=.04),
        dict(name='plug', model='cable_bnc_plug', at=[.007, .065, .00108], yaw=35, **loose('metal', .012), joints=PLUG),
        dict(name='panel', model='white_panel', at=[0, 0, 0]),
        dict(name='bench', model='connector_bench', at=[0, 0, -.012])],
    views=[dict(eye=(.15, -.22, .27), target=(0, .04, .02), fov=39), dict(wrist=1)])


def success(r):
    R, p = r.frame('plug/nut'); yaw = np.degrees(np.arctan2(R[1, 0], R[0, 0]))
    off = (LUGS+90-81-yaw+90) % 180-90                      # two slots; the notch lies 81 degrees clockwise of the way in
    return dict(locked=bool(abs(off) < 4 and np.hypot(*p[:2]) < .0003 and abs(p[2]-REF+.00034) < .00025), seated=bool(abs(r.track('plug')[-1, 2]-REF) < .0002 and r.tilt('plug') < 2),
                released=bool(np.linalg.norm(r.points('plug/nut', 'hand'), axis=1).min() > .03), still=bool(r.speed('plug') < .005), turn_off=float(round(off, 1)))
