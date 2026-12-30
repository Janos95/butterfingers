"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/TRI/success/2024-02-01/Thu_Feb__1_15%3A07%3A00_2024/recordings/MP4/14549178.mp4 | 0.1–6.3 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

DROID TRI+52ca9b6a+2024-02-01-15h-07m-00s CC BY 4.0.
1280x720 wrist, 5.5 s, bottle base ~156 px across. From the left seam at
(740,80) around the inside hem to (830,230), ~175 px along the chord,
~136 px to the opposite fold, so about 74 x 58 mm clear for a 66 mm bottle.
Oblique view, far edge obscured, seam depths and empty PET weight estimated.
Only the active robe panel and its patch are cloth. Sleeves and rear panel fixed.
"""
import numpy as np
from engine.materials import loose
from engine.soft import grid


def pocket():
    # The vertical wale runs from the hanger down to the hem. Sew the patch
    # along three sides, with a little extra width at its open end.
    p, t = grid((.112, .136), .014)
    p[:, 1] -= .068
    # Turn the diagonal at the sewn corner so the two faces have no shared triangle.
    t[70], t[150] = [77, 88, 78], [88, 89, 78]
    u, z = p.T
    front = np.arange(len(p))
    inner = (abs(u) < .0559) & (z > -.1359)
    front[inner] = len(p)+np.arange(inner.sum())
    fx = np.clip((z+.136)/.095, 0, 1)
    a = u/.056
    y = .070*np.sin(.8*a)
    x = .070*(np.cos(.8*a)-np.cos(.8))
    angle = 1.11*a
    fy = .05605*np.sin(angle)
    dx = -.05605*(np.cos(angle)-np.cos(1.11))
    patch = np.c_[x+(dx-x)*fx, y+(fy-y)*fx, z]
    xyz = np.vstack((np.c_[x, y, z], patch[inner]))
    face = np.c_[u*(1+.105*fx), z]
    tri = np.vstack((front[t], t[:, ::-1]))
    flat = np.vstack((face[t], (p*[-1, 1])[t[:, ::-1]]))
    rim = np.flatnonzero(z > -.001)
    bottom = np.flatnonzero(z < -.1359)
    # Extend the backing to the hanger, sharing the rear edge of the opening.
    q, f = grid((.112, .367), .014)
    q[:, 1] += .367/2
    join = abs(q[:, 1]) < 1e-6
    nodes = np.empty(len(q), int)
    nodes[join] = rim
    nodes[~join] = len(xyz)+np.arange((~join).sum())
    rows = (~join).sum()//len(rim)
    xyz = np.vstack((xyz, np.c_[np.repeat(x[rim], rows), np.repeat(y[rim], rows), q[~join, 1]]))
    tri = np.vstack((tri, nodes[f[:, ::-1]]))
    flat = np.vstack((flat, (q*[-1, 1])[f[:, ::-1]]))
    return dict(name='robe', stuff='terry', at=(.461, .218, .260), net=(xyz, tri, flat),
                pins=np.flatnonzero(xyz[:, 2] > .366).tolist(), colour=(.21, .28, .41),
                parts=dict(rim=np.r_[front[rim], rim[-2:0:-1]].tolist(), bottom=bottom.tolist()))


scene = dict(task='water_in_robe', title='Leave the water bottle upright and deep in the pocket of the hanging blue robe.',
             objects=[dict(name='bottle', model='water_bottle_for_robe', at=[.376, -.172, .0001], **loose('plastic', .035)),
                      dict(name='rack', model='bathrobe_rack', at=[.461, .218, .260]),
                      dict(name='table', model='low_desk', at=[0, 0, 0])],
             sheets=[pocket()],
             views=[dict(eye=(-.18, -.52, .62), target=(.412, .046, .208), fov=52)])


def success(r):
    rot, base = r.frame('bottle')
    cloth = r.sheet('robe')
    rim = (cloth.part('rim')-base) @ rot
    # The hem has to encircle the bottle axis, not just lie close to it.
    a = np.arctan2(rim[:, 1], rim[:, 0])
    winding = np.unwrap(np.r_[a, a[:1]])
    return dict(inside=abs(winding[-1]-winding[0]) > np.pi,
                deep=.090 < rim[:, 2].mean() < .185 and rim[:, 2].min() > .045,
                upright=rot[2, 2] > .8, released=np.linalg.norm(r.points('bottle', 'hand'), axis=1).min() > .03,
                still=r.speed('bottle') < .03)
