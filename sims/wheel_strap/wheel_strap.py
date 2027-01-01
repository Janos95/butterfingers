"""Source: https://holoassist.github.io/ (dataset) | 223.5–231 s | Licence: CDLA-Permissive-2.0

Wang et al., HoloAssist R113-9Aug-Navvis-Part2. Lift the second scanner wheel,
turn its axle into the lid and stretch the doubled black strap over its face.
Estimates from hands and tire proportions: 360 mm diameter, 48 mm tire,
900 g per wheel. Case held open, firm foam treated as rigid. The dark
support under the loose wheel is represented by a raised equipment pad.
Cord elasticity, mass and friction estimated. The hand hides the fastening,
modelled here as a mushroom stud on the right and a sewn loop on the left.
A narrow elastic strip approximates the cord. Its dimensions and modulus
(4 x 5 mm and 1.1 MPa) are guesses. The person braces the lid with one
hand. Here it stands open while the arms pass the loop between them.
"""
import numpy as np

from engine.materials import loose
from engine.strands import strip
from tools.run import path


def strap():
    # A hanging U. Distribute the stations uniformly by arc length.
    a = np.linspace(0, np.pi, 101)
    p = np.c_[-.225-.024*np.cos(a), np.full(len(a), .099), .048-.024*np.sin(a)]
    p = np.vstack([[-.249, .099, .367], p, [-.201, .099, .367]])
    s = np.r_[0, np.linalg.norm(np.diff(p, axis=0), axis=1).cumsum()]
    line = np.array([np.interp(np.linspace(0, s[-1], 65), s, v) for v in p.T]).T
    return strip('loop', line, [0, 1, 0], s[-1], .004, .005, 1.1e6, 1050, .6,
                 sewn=[0, -1], slow=.003, colour=(.028, .024, .023))


scene = dict(
    title='Lift the loose wheel and stand it in the cream cradle in front of the other wheel, axle into the lid. Stretch the black elastic loop from the left across the front wheel and hook it around the silver button on the right. Let go of both.',
    task='holo_r113_223_231', hands=2, exposure=1.8,
    objects=[
        dict(name='wheel', model='survey_wheel', at=[0, -.2, .1542], **loose('rubber', .90)),
        dict(name='rear', model='survey_wheel', at=[0, .204, .2413], quat=[-2**-.5, 0, 0, 2**-.5], **loose('rubber', .90)),
        dict(name='case', model='survey_case', at=[0, 0, 0]),
        dict(name='table', model='table', at=[0, -.19, 0]),
        dict(name='room', model='room', at=[0, 0, 0]),
    ],
    sheets=[strap()],
    views=[dict(eye=(.51, -1.05, .79), target=(0, -.035, .254), fov=52),
           dict(eye=(-.4, -.8, .48), target=(0, .06, .282), fov=47)],
)


def demo():
    def hand(side):
        a = np.radians(54)
        u = np.array([side*np.cos(a), -np.sin(a), 0])
        k = []

        # Carry the rim with the two hands at a fixed angle to the axle.
        def pose(t, y, z, angle, rad, gap):
            c, s = np.cos(np.radians(angle)), np.sin(np.radians(angle))
            rot = np.array([[1, 0, 0], [0, c, s], [0, -s, c]])
            x, back = rot[:, 2]*side, rot @ u
            k.append((t, [0, y, z]+rad*back, np.column_stack([x, np.cross(back, x), back]), gap))

        pose(0, -.10, .26, 0, .29, .02)
        pose(.75, -.20, .154, 0, .223, .077)
        pose(1.2, -.20, .154, 0, .155, .077)
        pose(1.45, -.20, .154, 0, .155, .077)
        pose(1.7, -.20, .154, 0, .155, .046)
        pose(1.95, -.20, .154, 0, .155, .046)
        pose(2.65, -.18, .344, 0, .155, .046)
        for i in range(1, 21):
            pose(2.65+i*.08, -.18+i*.012, .353, i*4.5, .155, .046)
        pose(4.65, .111, .344, 90, .155, .046)
        pose(5, .111, .311, 90, .155, .046)
        pose(5.25, .111, .311, 90, .155, .046)
        pose(5.5, .111, .311, 90, .155, .063)
        pose(6, .111, .311, 90, .240, .063)
        pose(6.7, -.09, .29, 90, .255, .063)
        toward = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]])
        if side < 0:
            # Lift the outer strand, keeping the left forearm above the right.
            b = np.radians(49)
            high = np.array([[1, 0, 0], [0, np.sin(b), -np.cos(b)], [0, np.cos(b), np.sin(b)]])
            k.extend([
                (7.6, (-.28, -.042, .19), toward, .054),
                (8.1, (-.28, .106, .19), toward, .054),
                (8.35, (-.28, .106, .19), toward, .054),
                (8.6, (-.28, .106, .19), toward, 0.),
                (8.85, (-.28, .106, .19), toward, 0.),
                (9.45, (-.25, -.055, .27), toward, 0.),
                (10.5, (-.035, -.049, .414), high, 0.),
                (12.82, (-.035, -.049, .414), high, 0.),
                (13.05, (-.035, -.049, .414), high, .045),
                (13.5, (-.1, -.134, .496), high, .045),
                (17., (-.25, -.13, .475), high, .045),
            ])
        else:
            # Thread closed fingers through the loop, then spread them around the button.
            def pull(t, x, y, z, a, gap=0., roll=0.):
                c, s = np.cos(np.radians(a)), np.sin(np.radians(a))
                b = np.radians(roll)
                axis = np.array([-c*np.cos(b), -s*np.cos(b), np.sin(b)])
                back = np.array([s, -c, 0])
                k.append((t, (x, y, z), np.column_stack([axis, np.cross(back, axis), back]), gap))

            pull(10.5, .218, -.11, .302, 25)
            pull(11.6, -.134, -.112, .340, 12)
            pull(12.22, -.154, .074, .343, 6)
            pull(12.8, -.063, .055, .320, 3)
            pull(13.4, .026, .057, .313, 0)
            pull(14., .128, .057, .27, -3)
            pull(14.6, .173, .053, .255, 0, .041, 90)
            pull(15., .241, .045, .254, 0, .046, 90)
            pull(15.5, .239, .098, .254, 0, .046, 90)
            pull(15.9, .207, .095, .254, 0, .046, 90)
            pull(16.5, .210, -.03, .254, 0, .046, 90)
            pull(17., .245, -.105, .30, 0, .046, 90)
        return path(k)
    return np.concatenate([hand(1), hand(-1)], axis=1)


def success(r):
    R, c = r.frame('wheel')
    p = r.sheet('loop').p.reshape(-1, 2, 3).mean(1)
    # Viewed from the front, the loop winds once around the post.
    # The bend must also lie behind the head.
    q = p[:, [0, 2]]-[.214, .254]
    turns = np.unwrap(np.arctan2(q[:, 1], q[:, 0]))
    front = p[np.abs(p[:, 0]) < .07]
    return dict(seated=abs(c[0]) < .025 and .086 < c[1] < .135 and abs(c[2]-.31) < .015 and R[1, 2] > .97,
                across=len(front) > 3 and (front[:, 1] < c[1]-.025).all(),
                hooked=abs(turns[-1]-turns[0]) > 5 and p[:, 0].max() > .225 and p[p[:, 0].argmax(), 1] > .075,
                released=r.released('wheel') and min(np.linalg.norm(p-r.frame(h)[1], axis=1).min() for h in ('hand', 'hand2')) > .05,
                steady=r.speed('wheel') < .05, x=c[0], y=c[1], z=c[2], axle=R[1, 2])
