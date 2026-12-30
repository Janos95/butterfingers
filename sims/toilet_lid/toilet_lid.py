"""Source: https://huggingface.co/datasets/simple-world-lab/HiFi-UMI-2K/resolve/main/chunk-0154/part-0000/videos/observation.images.head_main/chunk-000/file-000.mp4#t=1327.840,1355.280 | 1327.840–1355.280 s | Licence: CC BY 4.0

Open and close the toilet lid. Recording: hifi3_open_and_close_the_toilet_lid.

The jaws take the right front corner of a hollow lid, lift it past upright (5.2 to 13.6 s), let go, come back over its top edge and push it down again
(16 to 23 s). The lid's front and right edge come from the wrist video, its height from the fingertips that rest on it at 4.8 and 23.4 s. Hinge, stop
angle and skirt were then chosen so that both jaws have room around the lid at every moment; places seen while opening and while closing differ by up to
2 cm in this recording. A damper in the hinge, usual for such lids, keeps the lid from falling ahead of the hand.
"""
import numpy as np

A = np.radians(-5.73)
c, s = np.cos(A), np.sin(A)
HINGE = np.array([-.016*c-.365*s, -.016*s+.365*c])       # at(0, 0): 12 mm left of the hinge's middle, 20 mm in front of it; the toilet faces -y, turned by A
at = lambda x, y, z=0.: [HINGE[0]+c*x-s*y, HINGE[1]+s*x+c*y, z]
YAW = -5.73

scene = dict(
    title='Open the toilet lid all the way, then close it again', task='hifi3_open_and_close_the_toilet_lid', exposure=1.2,
    objects=[
        dict(name='toilet', model='smart_toilet', at=at(.012, .020), yaw=YAW, joints={'lid': dict(mass=1.3, damping=9., friction=.2, mu=.4)}),
        dict(name='carton', model=('carton', dict(size=(.62, .80, .58))), at=at(.915, -.20), yaw=YAW),
        dict(name='neighbour', model='smart_toilet', at=at(-.98, 0), yaw=YAW),
        dict(name='far', model='toilet', at=at(-1.75, -.10), yaw=YAW),
        dict(name='bracket', model='wall_bracket', at=at(-.235, .2498, 1.01), yaw=YAW),
        dict(name='room', model=('bathroom', dict(X0=-2.6, X1=2.4, Y1=.25, windows=())), at=at(0, 0), yaw=YAW),
    ],
    views=[dict(eye=at(.75, -1.20, 1.15), target=at(.0, -.15, .52), fov=56), dict(eye=at(-.85, -1.0, 1.05), target=at(.02, -.15, .52), fov=56)],
)


def success(r):
    q = np.array([r.angle('toilet/lid', i) for i in range(0, len(r.states), 5)])
    hand = np.linalg.norm(r.points('toilet/lid')-r.frame('hand')[1], axis=1).min()
    last = r.angle('toilet/lid')
    return dict(opened=q.max() > 85, closed=abs(last) < 2, still=abs(last-q[-min(10, len(q)):]).max() < .5, released=hand > .10, top_deg=float(q.max()), lid_deg=last, hand_mm=1e3*hand)
