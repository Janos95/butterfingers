"""Source: https://rh20t.github.io/ (dataset) | 0.1–34.6 s | Licence: CC BY-NC 4.0

Dial a three on an old telephone with a wooden stick. RH20T (CC BY-NC 4.0, NON-COMMERCIAL), configuration 1, episode 3663 (task 86): the robot takes the stick from the cloth, puts its end into the third
finger hole and turns the dial to the stop.

From the recorded way of the hand and from the pictures: dial 88 mm, its middle 12 cm above the cloth, leaning back 45 degrees; twelve holes of 12.5 mm on a circle of 71 mm, 25.8 degrees apart (circle fitted to the way, 1 mm);
stick 110 x 9 mm (jaws at 6.3 mm, soft pads); the place of the stick. The body's shape to about 10 %, its gilding only roughly. Guesses: how deep the holes are (4.5 mm), the spring (1.1 N at a hole at rest, 1.5 N at the
stop), the phone's weight. The handset is fixed. The path is ours.
"""
import numpy as np

FIRST, PITCH, RING, STOP = 29., 25.8, .0355, -35.        # as in models/phone_dial.py
FACE, PHONE = 77.5, (.514, -.238)
WHICH = 3
# the stick (4.5 mm) comes to lie on the stop (2.4 mm to each side), and it leads the hole by the play of 1.75 mm
ASKED = FIRST+PITCH*(WHICH-1)-STOP-np.degrees(np.arcsin((.0045+.0024)/RING))-np.degrees(.00175/RING)

scene = dict(
    title='Use the wooden stick to dial just the number 3 once on the old telephone. Leave the phone in place with the dial back at rest.',
    task='dial_three_with_stick', exposure=1.1, clearance=.6,
    objects=[
        dict(name='stick', model='beech_stick', at=[.555, .032, .0046], yaw=60., mass=.0052, friction=.45, roll=.0005),
        dict(name='phone', model='dark_phone', at=[*PHONE, .0002], yaw=FACE, mass=1.7, friction=.7, roll=.0005,
             joints={'dial': dict(mass=.06, friction=.003, damping=.006, stiffness=.008, rest=-4.5, mu=.35)}),
        dict(name='table', model='phone_table', at=[0, 0, 0]),
        dict(name='room', model=('piggy_room', dict(ground=-.9)), at=[0, 0, 0]),
    ],
    views=[dict(eye=(.95, .50, .50), target=(.53, -.10, .08), fov=45), dict(eye=(.75, .20, .40), target=(.53, -.16, .10), fov=40)],
)


def success(r):
    q = np.degrees(r.states[:, r.index('phone/dial'), 13])
    k = int(q.argmax())
    # one pull of the dial only: a real one counts from about the first hole on
    pulls = int((np.diff((q > 35).astype(int)) > 0).sum())
    a = np.radians(FIRST+PITCH*(WHICH-1)+90-q[k])
    R, t = r.frame('stick', k)
    ends = [np.linalg.norm(r.local(t+s*.0545*R[:, 0], 'phone', k)-hole(a)) for s in (-1, 1)]
    return dict(to_the_stop=q[k] > ASKED-6, not_further=q[k] < ASKED+9, only_once=pulls == 1, with_the_stick=min(ends) < .012, dial_ran_back=q[-1] < 4, phone_stands=r.tilt('phone') < 3,
                phone_stays=np.linalg.norm(r.track('phone')[-1]-r.track('phone')[0]) < .05, turned=float(q[k]), asked=float(ASKED), pulls=pulls, end_mm=1e3*min(ends))


def hole(a, deep=.0035):
    """The place at the angle a (counter-clockwise from the dial's down-slope direction) on the circle of holes, `deep` below the face, in the phone's frame."""
    c, s = RING*np.cos(a), np.sqrt(.5)
    return np.array([.075+s*(c-deep), RING*np.sin(a), .122+s*(-c-deep)])
