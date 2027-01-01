"""Source: https://huggingface.co/datasets/EgoSteer/EgoSteer-RealWorld/resolve/main/videos/observation.images.head/chunk-000/file-235.mp4#t=352.9,365.8 | 352.9–365.8 s | Licence: Apache 2.0

EgoSteer episode 5630, head camera, 0–12.9 s. Two cuts towards the
operator, left then right. Estimate a standard 52-card poker deck,
63 by 88 by 0.30 mm per card. Offsets estimated against the card width.
Back pattern recoloured from turn_onto_ten, unseen faces illustrative.
"""
import numpy as np
from models.card_faces import faces
from tools.run import path

N = 52


def deck():
    back, front, width = faces('nine')
    pink = back.copy()
    pink[back[:,:,0] < 90] = [192, 43, 91]
    pink[(back[:,:,0] >= 90) & (back[:,:,0] < 250)] = [255, 207, 224]
    return [dict(name=f'card{i}', stuff='card', size=(.088, .063), grid=.04,
                 at=(0., 0., .000152 + i*.000302), yaw=np.pi/2, rough=.45,
                 faces=(pink, front, width)) for i in range(N)]


scene = dict(task='three_card_piles', exposure=1.55,
             title='Cut the pink deck into three separate face-down stacks. Leave one stack at the original spot and place the other two closer to the robot base, one to each side of the original stack. Release all the cards.',
             sheets=deck(),
             objects=[dict(name='table', model=('card_table', dict(blue_grey=True)), at=[0, 0, 0]),
                      dict(name='room', model='room', at=[0, 0, 0])],
             views=[dict(eye=(-.34, -.21, .29), target=(-.012, -.052, .024), fov=44),
                    dict(eye=(-.27, -.27, .18), target=(0, -.035, .01), fov=36)])


def demo():
    keys = [(0, (.18, -.13, .15), np.eye(3), .055)]
    def go(dt, p, gap):
        keys.append((keys[-1][0]+dt, p, np.eye(3), gap))
    for x, y, z in [(-.098, -.09, .0185), (.055, -.104, .0136)]:
        go(.65, (0, 0, .044), .078)
        go(.32, (0, 0, z), .078)
        go(.22, (0, 0, z), .06310)
        go(.12, (0, 0, z), .06310)
        go(.14, (0, 0, z+.011), .06310)
        go(.50, (x, y, z+.011), .06310)
        go(.20, (x, y, .0105), .06310)
        go(.18, (x, y, .0105), .078)
        go(.35, (x, y, .065), .078)
    go(.6, (.18, -.13, .15), .078)
    return path(keys, soft=.07)


def success(r):
    cards = [r.sheet(f'card{i}') for i in range(N)]
    p = np.array([c.p.mean(0) for c in cards])
    d = np.linalg.norm(p[:, None, :2]-p[None, :, :2], axis=2)
    groups = []
    left = np.ones(N, bool)
    while left.any():
        group = d[np.flatnonzero(left)[0]] < .032
        groups.append(group)
        left[group] = False
    centres = np.array([p[g,:2].mean(0) for g in groups])
    stacks = all(g.sum() >= 2 and d[g][:,g].max() < .032 and p[g,2].min() < .001 for g in groups)
    return dict(three=len(groups)==3, stacks=stacks,
                separate=all(d[g][:,~g].min() > .066 for g in groups if (~g).any()),
                original=np.linalg.norm(centres, axis=1).min() < .04,
                front_left=any(x < -.035 and y < -.04 for x,y in centres),
                front_right=any(x > .02 and y < -.04 for x,y in centres),
                flat=all(np.ptp(c.p[:,2]) < .006 and np.cross(*(c.p[c.tri[0,1:]]-c.p[c.tri[0,0]]))[2] > 0 for c in cards),
                released=all(c.let_go() and c.still() < .005 for c in cards))
