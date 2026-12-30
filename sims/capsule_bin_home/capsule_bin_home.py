"""Source: https://holoassist.github.io/ (dataset) | 116–163.4 s, 139–152.5 s | Licence: CDLA-Permissive-2.0

Empty the capsule container of a coffee machine and put all of it back. A chain in ROUGH form.

Recording: HoloAssist R060-14July-Nespresso, 116-163.4 s in one piece (CDLA-Permissive-2.0): the drip tray is pulled out of the machine with the clear container on it, the container lifted out of its pan, one blue capsule tipped into the
purple waste bin at the edge of the table, the container put back into the pan and the tray slid home. Left out: between them the person also pours water out of the tray (130-153 s). R030-12July-Nespresso 139-152.5 s: there the
container went in wrong first. The pan takes the container only square and with its tall wall at the grille; with an edge on the pan's rim the unit stands too high for the bay.
Smallest gaps: .8 mm each side between container and pan, 1.5 mm each side between pan and bay (both guessed, the film shows only that they are small). Hidden: the container's walls and the hand cover the pan's rim; the bay is
dark and the spout hangs over it.
Measured in two pictures by the machine's width (111 mm, data sheet of the Pixie), +-4 mm: grille 104 long, pan 100 x 84, container about as high as the 94 mm paper cup, its slope. Capsule 37 mm across (OriginalLine).
STAND-INS: the machine stands fixed; the bay's floor is the table (in reality a thin plate); the handle does not move; the bag in the bin is firm. Play, weights, friction and the bin's size and place (+-5 cm) are guesses.
"""
import numpy as np

from engine.materials import loose

FLOOR = .0025                                            # the pan's floor
BIN, TURN, HIGH = np.array([.255, -.575, -.3695]), 32., .378       # the bin's rim: its middle
scene = dict(
    title="Empty the coffee machine's clear container: the used blue capsule ends in the purple waste bin. Then everything is back: the container all the way down in the black pan of the drip tray, its tall wall next to the metal grille, and the tray in the machine as far as it goes",
    task='capsule_bin_home', exposure=1.15, floor=-.75,
    objects=[
        dict(name='container', model='capsule_bin', at=[0, .0017, FLOOR+.0002], **loose('plastic', .110)),
        dict(name='tray', model='pixie_tray', at=[0, -.0003, .0001], **loose('plastic', .190)),
        dict(name='capsule', model='used_capsule', at=[.012, .038, FLOOR+.0026], yaw=20., **loose('metal', .012)),
        dict(name='machine', model='pixie', at=[0, 0, .0001]),
        dict(name='waste_bin', model='waste_bin', at=BIN.tolist(), yaw=TURN),
        dict(name='cup', model='takeaway_cup', at=[-.200, -.045, .0001], **loose('paper', .11)),
        dict(name='capsules', model='capsule_box', at=[-.210, .170, .0001], yaw=8.),
        dict(name='office', model='capsule_table', at=[-.05, -.05, 0])],
    views=[dict(eye=(-.42, -.62, .50), target=(.05, -.18, .02), fov=55), dict(eye=(.55, -.95, .45), target=(.10, -.30, -.10), fov=50)],
)


def success(r):
    Rt, t = r.frame('tray'); Rc, c = r.frame('container'); p = Rt.T@(c-t)-[0, .0020, FLOOR]; R = Rt.T@Rc
    yaw = lambda M: float(np.degrees(np.arctan2(M[1, 0], M[0, 0])))
    a = np.radians(TURN); q = r.frame('capsule')[1]-BIN; q = np.array([np.cos(a)*q[0]+np.sin(a)*q[1], -np.sin(a)*q[0]+np.cos(a)*q[1], q[2]])
    return dict(capsule_in_bin=bool(abs(q[0]) < .19 and abs(q[1]) < .135 and -HIGH < q[2] < -.03), container_down=bool(abs(p[2]) < .0012 and np.degrees(np.arccos(min(1, R[2, 2]))) < 1.5),
                tall_wall_at_grille=bool(abs(yaw(R)) < 4 and abs(p[0]) < .003 and abs(p[1]) < .003), tray_home=bool(abs(t[0]) < .004 and t[1] > -.004 and abs(yaw(Rt)) < 3 and abs(t[2]) < .002),
                released=np.linalg.norm(r.points('container', 'hand'), axis=1).min() > .03, still=max(r.speed('tray'), r.speed('container')) < .01, too_high_mm=1e3*float(p[2]), tray_out_mm=-1e3*float(t[1]))
