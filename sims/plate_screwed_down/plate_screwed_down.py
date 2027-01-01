"""Source: https://huggingface.co/datasets/jackvial/screwdriver-391 (dataset) | 1.5–5.5 s | Licence: CC BY 4.0

Screw the orange plate down with the powered screwdriver.

Recording: jackvial/screwdriver-391, episode 200, 1.5-5.5 s (CC BY 4.0). A small arm carries a motor screwdriver in place of a hand. The bit comes down beside the screw's head, is moved over, drops into the socket, turns the screw in and lifts.
The scene follows the preparation orange_plate_screw of another builder (surg_6).

Smallest gap: a 3 mm hexagon in a socket of 3.14 mm. Hidden: the driver's case covers bit and screw from the wrist camera, and once the bit is on the head nobody sees whether it is in the socket. Beside the socket it spins on the head.
Physics: real M4 thread (metric_contacts), loose plate, motor that runs while the bit is pressed (3 N, 120 rpm, stalls at .15 Nm) and turns the case the other way.
STAND-INS: the driver is held in the hand (in the film it is the hand). Assumed: hexagon socket of a cap screw, plate 48 x 24 x 4.5 mm, 2.8 mm to go, motor values. The 7 mm of the screw under its head are drawn without thread, they turn in the insert all the same. Only M4 is from the data set's card.
"""
import numpy as np

from engine.materials import loose

BAR, THICK, PITCH, UP = .042, .0045, .0007, .0028        # top of the bar, the plate, the thread, how far the screw still has to go
SHOULDER = BAR+THICK+.0001+UP                            # under the screw's head at the start
TURN = 2*np.pi*(THICK+.0001+UP)/PITCH                    # its thread fits the insert's at this angle
TIP, GRIP = (-.045, -.050, .105), .104                   # the bit's tip at the start; the hand holds the case so far above it
START = [*TIP[:2], TIP[2]+GRIP, 0, 0, 0, 1, .0280]

scene = dict(
    title='Screw the orange plate down with the powered screwdriver that you hold: its bit turns by itself as long as it is pressed. Drive the screw in until its head sits on the plate and the plate lies flat and straight on the black bar, then lift the screwdriver off',
    task='plate_screwed_down', exposure=1.3, holding=.0280, squeeze=.022, floor=-.75, metric_contacts=True,
    objects=[
        dict(name='driver', model='power_driver', at=list(TIP), joints=dict(bit=dict(mass=.006, friction=.0002, damping=.00001, mu=.2, motor=dict(rpm=-120, trigger=3., stall=.15))), **loose('plastic', .16)),
        dict(name='screw', model='cap_screw', at=[0, 0, SHOULDER], quat=[float(np.cos(TURN/2)), float(np.sin(TURN/2)), 0., 0.], thread_mu=.15, **loose('metal', .0021)),
        dict(name='plate', model='orange_plate', at=[0, 0, BAR+.0001], **loose('plastic', .0060)),
        dict(name='insert', model=('metric_nut', dict(d=.004, pitch=PITCH, height=.008, flats=.007, play=.00012)), at=[0, 0, BAR], quat=[1., 0., 0., 0.], thread_fixed=True),
        dict(name='bar', model='tapped_bar', at=[0, 0, BAR]),
        dict(name='bench', model='dark_workbench', at=[0, 0, 0])],
    views=[dict(eye=(.20, -.34, .30), target=(-.01, -.01, .06), fov=36), dict(eye=(-.30, -.20, .24), target=(-.005, 0, .06), fov=36)],
)


def success(r):
    s, p = r.track('screw')[-1], r.track('plate')[-1]
    R = r.frame('plate')[0]; yaw = np.degrees(np.arctan2(R[1, 0], R[0, 0])); gap = s[2]-(p[2]+THICK)
    return dict(head_on_plate=bool(abs(gap) < .00025), upright=r.tilt('screw', axis=(0, 0, -1)) < 2, plate_flat=bool(r.tilt('plate') < 1 and abs(p[2]-BAR) < .0003), straight=bool(abs(yaw) < 12 and np.hypot(*p[:2]) < .001),
                lifted=r.frame('driver')[1][2] > s[2]+.010, still=bool(np.ptp(r.track('plate')[-50:], 0).max() < .0003), gap_mm=1e3*float(gap), yaw=float(yaw))
