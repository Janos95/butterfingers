"""Source: https://holoassist.github.io/ (dataset) | 5–113 s | Licence: CDLA-Permissive-2.0

Change a plug-in relay in a switch cabinet: lever down, door open, old relay out and away, new one in, door shut, lever up. HoloAssist R202-7Nov-CircuitBreaker, 5 to 113 s (CDLA-Permissive-2.0).

A CHAIN of seven steps in the order of the film: 6-10 s the main lever down, 12-15 s the door open, 29-35 s the small clear relay pulled out of its socket between transformer and contactor,
49-51 s laid aside, 75-99 s the new one taken from a red tool box, first pushed in the wrong way round (83-86 s), turned, pushed in and pressed home, 103-109 s the door shut, 110-113 s the lever up.
What matters: a finger on the lever's axle stands before a lip on the inside of the door as long as the lever is up, so the door opens and shuts only with the lever down; the relay goes in only one way round; the contacts hold it, so it is
pulled straight out with some 10 N and pushed in against them. The new relay lies on its side: it must be turned by 90 degrees, the right way. A relay that falls down is hard to get back.
Gaps: blades .5 x 2.8 in slots .66 x 3.4 (.08 above and below, .3 beside), a funnel of .5 mm before them; housing .4 beside the rims; finger and lip 2 mm.
HIDDEN: finger and lip behind the door; blades and slots while the relay is pushed in (hand and relay cover them); the socket until the door is open.
Sizes: relay 21.5 x 28 x 35.5 with blades of 2.8 x .5 x 6.4 as in the drawings of this usual kind; the rest from the pictures, scale from the relay and the hand, +-15 %.
GUESSED: the rows of the blades (uneven, because it goes in one way only), the door's lock (the film only shows that the lever is thrown first), force of the contacts, friction of lever and door, weights.
STAND-INS: the cabinet is cut down to 380 x 440 x 160 (its door is about 60 cm wide in the film), lever shortened to 78; the contacts are two sprung strips, one for each row; the tool box is shut and stands on a table beside the cabinet with
the relay on its lid (in the film open on the floor some steps away). Left out: the clear cover, most cables, the breakers on the left, the writing on the signs.
PATH: our own (the film shows bare hands).
"""
import numpy as np

from engine.materials import catch, hinge, loose, slide

SPRING = slide(.01, 'bearing', stiffness=1e4, rest=-.0012)
CAB = (0., .10, 0.)
BOX, TURN = (.36, -.10), -15.                             # the red box and how it stands
c, s = np.cos(np.radians(TURN/2)), np.sin(np.radians(TURN/2))
NEW = [BOX[0]-.02*np.cos(np.radians(TURN))-.012*np.sin(np.radians(TURN)), BOX[1]-.02*np.sin(np.radians(TURN))+.012*np.cos(np.radians(TURN)), .0923+.01075]
scene = dict(
    title='The burnt brown relay in the switch cabinet is changed for the clear one that lies on the red box: the clear one sits fully in the same socket, the brown one lies on the table, the door is shut and the main lever beside it is up again', task='relay_in_cabinet', exposure=1.5, clearance=.2,
    objects=[
        dict(name='cabinet', model='cabinet_cabinet', at=list(CAB), joints=dict(door={**hinge(1.3, .33), **catch(4., .33)}, lever={**hinge(.12, .09, 'stiff'), 'angle': 49.8}, spring_left=SPRING, spring_right=SPRING)),
        dict(name='old', model=('cabinet_relay', dict(burnt=1)), at=[CAB[0]-.020, CAB[1]+.1239, .200], **loose('plastic', .036)),
        dict(name='new', model='cabinet_relay', at=NEW, quat=[s*.70711, -c*.70711, s*.70711, c*.70711], **loose('plastic', .036)),
        dict(name='toolbox', model='cabinet_toolbox', at=[*BOX, .0002], yaw=TURN, **loose('metal', 1.6)),
        dict(name='table', model='cabinet_table', at=[0, 0, 0]),
    ],
    views=[dict(eye=(.60, -.88, .76), target=(.12, -.03, .15), fov=50), dict(eye=(.02, -.42, .30), target=(-.02, .22, .20), fov=45)],
)


def success(r):
    R, p = r.frame('new'); at = r.local(p, 'cabinet')-np.array([-.020, .124, .200])                     # the cabinet stands straight, so R is the relay's turn in it
    off = float(np.degrees(np.arccos(np.clip((np.trace(R)-1)/2, -1, 1))))
    q = r.frame('old')[1]; door, lever = r.angle('cabinet/door'), r.angle('cabinet/lever')
    return dict(new_in=bool(abs(at[1]) < .0006 and np.hypot(at[0], at[2]) < .001 and off < 3), old_on_table=bool(-.002 < q[2] < .045 and q[0] > .25), door_shut=door < 1, lever_up=lever > 42,
                still=max(r.speed(k) for k in ('new', 'old', 'cabinet/door', 'cabinet/lever')) < .03, released=min(np.linalg.norm(r.points(k, 'hand'), axis=1).min() for k in ('new', 'old')) > .03,
                out_mm=-1e3*float(at[1]), turned_deg=off, door_deg=door, lever_deg=lever)
