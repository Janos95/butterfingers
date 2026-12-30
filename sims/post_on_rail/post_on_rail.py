"""Source: https://huggingface.co/datasets/FraunhoferIPK/IndEgo | 4–53 s | Licence: CC BY 4.0

Put a post with two feet on a rail and tighten its two screws. IndEgo, Mistake_Detection, task 23 (Fraunhofer IPK), 4 to 53 s, CC BY 4.0, https://huggingface.co/datasets/FraunhoferIPK/IndEgo ; one hand.

In the film: an upright of the same profile, with an angle bracket on two sides, is set on the base profile; the screws hang in the brackets with their slot nuts below, the nuts go down into the slot, and a red screwdriver tightens one
screw after the other. In 17 of the 27 takes of this work that are marked as wrong, a part was left loose.

A nut goes into the slot lengthwise. Only turning the screw clockwise takes it along until it stands across; from there on the screw pulls it up, 1 mm for each turn. The foot covers the nut from the first moment to the last, and the head of
the screw sits on the foot all the time: a screw that is only half done looks the same as a tight one, and turning back with the bit still in the head undoes both without a sign.
Different from the film: the hand holds the post at the start, the screwdriver stands in a wooden block, the crossbar and the camera that come later are left out, and the post is cut to 200 mm.
Guessed: profile 40 x 40 mm with an 8 mm slot, screws M6 x 16 with a 5 mm hexagon, hammer nuts 7 x 16 mm, weights, .8 mm of slack below the lips; the room in the slot is a little deeper than usual so that the nut turns freely.
"""
import numpy as np

from engine.materials import loose

RAIL, PLATE, LIP, COLLAR, PITCH = .040, .005, .0045, .003, .001
SLACK = .0008                                            # how far the nuts hang below the lips
DEEP = PLATE+LIP-COLLAR                                  # from under a screw's head to the top of its nut when all is tight
HOLES = dict(left=-.040, right=.040)                     # the two feet of the post
START, HELD = np.array([-.02, -.14, .110]), .040         # foot of the post at the start; it is held at the top, 40 mm thick
STAND = np.array([.17, -.14])
OWN = 15.                                                # yaw of the driver in its stand, degrees; its flats look to OWN+30, +90 ...
TIP = .015                                               # the driver's tip in its stand
THREAD = dict(d=.006, pitch=PITCH)


def down(yaw):
    """z down, x towards yaw (radians, from above)."""
    return [float(np.cos(yaw/2)), float(np.sin(yaw/2)), 0., 0.]


def fastener(side, at, dist, yaw=0.):
    """Screw with its head on the foot and the nut `dist` below that, lengthwise in the slot (yaw 0)."""
    p = np.array(at)+[HOLES[side], 0, PLATE]
    return [dict(name='screw_'+side, model='slot_screw', at=p.tolist(), quat=down(yaw+2*np.pi*dist/PITCH), thread_mu=.15, **loose('metal', .006)),
            dict(name='nut_'+side, model='hammer_nut', at=(p-[0, 0, dist]).tolist(), quat=down(yaw), **loose('metal', .005))]


scene = dict(
    title='Fasten the post that you hold to the rail so that it cannot be pulled off, and put the red screwdriver back into its wooden stand. Two screws hang in the feet of the post, each with a nut below: both nuts '
          'go into the slot of the rail, the feet lie flat on it, and then both screws are turned clockwise with the screwdriver until they are tight. In the end each nut stands across the slot, pulled up against it from below, and '
          'the head of each screw sits on its foot', task='post_on_rail', holding=HELD, metric_contacts=True, objects=[
        dict(name='post', model='slotted_post', at=START.tolist(), **loose('metal', .42)), *fastener('left', START, DEEP+SLACK), *fastener('right', START, DEEP+SLACK),
        dict(name='driver', model='hex_driver', at=[*STAND.tolist(), TIP], yaw=OWN, **loose('plastic', .09)),
        dict(name='rail', model='slotted_rail', at=[0, 0, 0]), dict(name='stand', model='slotted_driver_stand', at=[*STAND.tolist(), 0]), dict(name='bench', model='rail_bench', at=[0, 0, 0])],
    views=[dict(eye=(.10, -.62, .42), target=(.02, -.03, .10), fov=48), dict(eye=(-.36, -.36, .30), target=(0, 0, .08), fov=45)])


def success(r):
    """Post down on the rail; under either foot the nut stands across the slot and is pulled up against its lips, the screw's head down on the foot; driver back in its stand."""
    R, p = r.frame('post')
    out = dict(post_down=bool(abs(p[2]-RAIL) < .0004 and R[2, 2] > np.cos(np.radians(.6)) and abs(p[1]) < .002 and abs(p[0]) < .068 and min(abs(R[1, 0]), abs(R[0, 0])) < .05))
    say = {}
    for side in HOLES:
        (S, s), (Q, q) = r.frame('screw_'+side), r.frame('nut_'+side)
        across = float(np.degrees(np.arcsin(np.clip(abs(Q[1, 0]), 0, 1)))); head, lip = 1e3*float(s[2]-p[2]-PLATE), 1e3*float(RAIL-LIP-(q[2]-COLLAR))
        out[side+'_nut_across'] = bool(across > 60 and np.hypot(*(s-q)[:2]) < .001)
        out[side+'_tight'] = bool(-.5 < head+lip < .08)
        say |= {side+'_across_deg': across, side+'_head_mm': head, side+'_lip_mm': lip}
    D, d = r.frame('driver')
    names = ['post', 'driver', *(a+'_'+b for a in ('screw', 'nut') for b in HOLES)]
    return out | dict(driver_back=bool(np.linalg.norm(d[:2]-STAND) < .006 and d[2] < .040 and D[2, 2] > .99), released=all(np.linalg.norm(r.points(n, 'hand'), axis=1).min() > .018 for n in ('post', 'driver')),
                      still=all(r.speed(n) < .02 for n in names)) | say
