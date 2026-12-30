"""Source: https://hd-epic.github.io/ (dataset) | 108.5–114 s | Licence: CC BY-NC 4.0

Shut the battery bay of a kitchen scale and stand the scale the right way up. A chain in ROUGH form.

Recording: HD-EPIC P09-20240622-150155, 108.5 to 114 s (CC BY-NC 4.0, NON-COMMERCIAL). A person holds the scale upside down in one hand, presses the three AAA cells home, takes the cover from the worktop, puts it on, turns the scale over and
stands it on the worktop. Ours lies on its glass on the worktop, because there is one hand only: the cover goes on, the scale is pushed over the worktop's edge until it can be gripped, turned over and stood on its feet.
Smallest gaps: .3 mm all round the cover; its two tabs go under an edge with .2 mm to spare and only if the cover comes in leaning; the nose holds by .8 mm. Hidden: tabs, slots and nose are under the cover. A cover that only lies in its
place looks right and falls out when the scale is turned.
Measured by the cells (44.5 mm) in three pictures: back about 125 x 180 (+-8), bay 50 across; thickness (16.5) and feet from its outline. GUESSED: tabs, nose and their play (the film shows two ears and a clip on the cover, no more), weights.
STAND-INS: the cells are fixed in the bay (springs hold them in reality); the nose runs on a sprung slide instead of bending; the display stays dark.
"""
import numpy as np

from engine.materials import loose

BACK, BAY = .0165, .035
LATCH = dict(mass=.001, friction=.05, damping=1., stiffness=1640., rest=-.0006, mu=.3)
scene = dict(
    title="Click the scale's battery cover shut in the scale's back, flush all round, then turn the scale over and stand it on its four feet on the wooden worktop, the glass side up",
    task='scale_cover_and_turn', exposure=.7,
    objects=[
        dict(name='scale', model='scale', at=[0, -.055, .0001], yaw=8., **loose('glass', .330)),
        dict(name='cover', model='scale_cover', at=[.045, .085, .0038], yaw=-12., joints={'latch': LATCH}, **loose('plastic', .007)),
        dict(name='tub', model='takeaway_cup', at=[.235, .040, .0001]),
        dict(name='potato_1', model='potato', at=[-.215, .065, .0001], yaw=70.), dict(name='potato_2', model='potato', at=[-.180, .160, .0001], yaw=10.), dict(name='potato_3', model='potato', at=[-.260, -.030, .0001], yaw=130.),
        dict(name='egg_1', model='hen_egg', at=[-.320, .120, .0001], yaw=20.), dict(name='egg_2', model='hen_egg', at=[-.300, .190, .0001], yaw=95.),
        dict(name='kitchen', model='wood_counter', at=[0, 0, 0])],
    views=[dict(eye=(.36, -.42, .36), target=(0, -.06, .01), fov=42), dict(eye=(-.32, -.46, .14), target=(.01, -.10, .02), fov=42)],
)


def success(r):
    (Rs, s), (Rc, c) = r.frame('scale'), r.frame('cover')
    p, R = Rs.T@(c-s)-[BAY, 0, BACK], Rs.T@Rc
    lean = np.degrees(np.arccos(min(1, R[2, 2])))
    ok = bool(abs(p[2]) < .0006 and abs(p[0]) < .0010 and abs(p[1]) < .0010 and lean < 1.)
    corner = np.array([[x, y, 0] for x in (-.088, .088) for y in (-.060, .060)])@Rs.T+s
    return dict(cover_shut=ok, glass_up=bool(Rs[2, 2] < -.9998), on_its_feet=bool(abs(s[2]-.0190) < .0010), on_worktop=bool(corner[:, 1].min() > -.222),
                released=r.released('scale', 'cover', hands=('hand',), clearance=.010), still=max(r.speed('scale'), r.speed('cover')) < .01, cover_mm=1e3*float(p[2]), lean=float(lean))
