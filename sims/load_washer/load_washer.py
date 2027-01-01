"""Source: https://huggingface.co/datasets/simple-world-lab/HiFi-UMI-2K/resolve/main/chunk-0104/part-0000/videos/observation.images.head_main/chunk-000/file-000.mp4#t=4356.72,4391.72 | 4356.72–4391.72 s | Licence: CC BY 4.0

Simple World Lab, HiFi-UMI-2K, chunk 0104 episode 268. Load two shirts.
Scale from the 595 mm Midea cabinet in the stairs scene. Basket shape and
position, folds, sizes and fabrics estimated. Each shirt is bunched lengthwise
in the basket. Front, back and the folds across the width are treated as
six layers moving together (about 52 cm wide open). The long folds are free.
"""
from pathlib import Path

import numpy as np

from engine.materials import hinge, layers, loose
from engine.soft import grid
from tools.run import path

X, Y, FLOOR = -.15, .265, -.30


def shirt(name, x, angle):
    p, t = grid((.561, .264), .033)
    u, v = p[t].mean(1).T
    # Short sleeves and a notch at the neck
    t = t[((abs(v) < .0991) | (u < -.148)) & ~((u < -.248) & (abs(v) < .0376))]
    ids, remap = np.unique(t, return_inverse=True)
    p, t = p[ids], remap.reshape(-1, 3)
    a = np.radians([79, 82, 0, -82, -79, 79, 83, 81, 0,
                    -81, -83, -79, 79, 82, 0, -82, -79])
    dx = np.r_[0, np.cumsum(.033*np.cos(a))]
    dz = np.r_[0, np.cumsum(.033*np.sin(a))]
    i = np.rint((p[:, 0]+.2805)/.033).astype(int)
    s, c = np.sin(angle), np.cos(angle)
    d, w = dx[i]-dx[8]-.0165, p[:, 1]
    start = np.c_[x+c*d-s*w, s*d+c*w, FLOOR+.022+dz[i]]
    if name == 'checked':
        colours = np.array([[.95,.74,.25], [.78,.93,.73], [.44,.68,.91], [.65,.40,.77]])
        colour = colours[(np.floor((u+.2805)/.066)+np.floor(v/.066)).astype(int) % 4]
    else:
        colour = (.92,.32,.055)
    return dict(name=name, net=(p,t), stuff=layers('tshirt',6), start=start, colour=colour)


scene = dict(
    title='Load both shirts from the basket into the open washer and let go. Most of each shirt must be in the drum. Loose ends may hang out.',
    task='load_washer_0104_268', exposure=1.3, floor=FLOOR, start_over='path first',
    objects=[
        dict(name='washer', model=('midea_washer', dict(side='left')), at=[X,Y,FLOOR],
             joints={'door': {**hinge(3., .49, 'stiff'), 'angle': 108.}}),
        dict(name='wrapped', model='wrapped_washer', at=[X-.78,Y+.08,FLOOR], yaw=6),
        dict(name='basket', model='white_laundry_basket', at=[.235,0,FLOOR+.0002], **loose('plastic',.65)),
        dict(name='room', model=('stairs_nook', dict(x0=-2.4, x1=2.4, y0=-2.6, y1=1.4)), at=[0,0,FLOOR]),
    ],
    sheets=[shirt('checked', .13, .057), shirt('orange', .34, -.066)],
    views=[dict(eye=(.55,-1.05,.70), target=(.06,.06,.01), fov=55),
           dict(eye=(.14,-.34,.98), target=(.14,.03,-.12), fov=52)])


saved = Path(__file__).with_suffix('.npz')
if saved.exists():
    with np.load(saved) as data:
        for part, start in zip(scene['sheets'], np.split(data['start'], 2)):
            part['start'] = start


def success(r):
    result = {}
    for name in ('checked', 'orange'):
        sheet = r.sheet(name)
        x, y, z = (sheet.p - [X, Y, FLOOR+.48]).T
        fraction = np.mean((y > 0) & (y < .401) & (np.hypot(x,z) < .236))
        result[name] = fraction > .5 and sheet.let_go()
        result[name+'_inside'] = float(fraction)
    return result


def demo():
    keys = []
    def point(dt, x, y, z, tilt, width):
        a = np.radians(tilt)
        c, s = np.cos(a), np.sin(a)
        rot = [[1,0,0], [0,c,-s], [0,s,c]]
        keys.append(((keys[-1][0] if keys else 0)+dt, (x,y,z), rot, width))

    point(0, .05, -.16, .19, 0, .07)
    for x, y in [(.131,-.018), (.339,.014)]:
        point(.57, x, y, .104, 0, .07)
        point(.60, x, y, -.264, 0, .07)
        point(.18, x, y, -.264, 0, .07)
        point(.72, x, y, -.264, 0, 0)
        point(.17, x, y, -.264, 0, 0)
        point(.83, x, y, .24, 0, 0)
        point(.67, X, -.055, .33, 65, 0)
        point(.43, X, .14, .245, 90, 0)
        point(.55, X, Y+.16, .185, 90, 0)
        point(.16, X, Y+.16, .185, 90, 0)
        point(.72, X, Y+.16, .185, 90, .07)
        point(.18, X, Y+.16, .185, 90, .07)
        point(.68, X, .036, .21, 90, .07)
        point(.55, .03, -.095, .27, 20, .07)
    return path(keys)
