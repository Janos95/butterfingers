"""Source: https://hd-epic.github.io/ (dataset) | 1076–1084 s | Licence: CC BY-NC 4.0

Put the chef's knife into the leftmost long slot of the wooden knife block in the open drawer.

Recording: HD-EPIC (CC BY-NC 4.0, non-commercial), P05-20240427-143353, 1,076 to 1,084 s, hands only. The person holds the knife in the left hand, opens the drawer with the right one, finds that the knife
does not fit into the middle slot and puts it into the leftmost one. Here the drawer stands open and the knife is in the hand from the start.

Measured in one picture, flattened with the glasses' usual lens and the directions of the drawer's edges (two sets of lines, 90.07 degrees apart), scale: drawer 46 cm wide (a 50 cm cabinet; the blade then comes out
17 to 18 cm long): block 143 mm wide, long slots 31 mm apart, the first 16 mm from its left side and 60 mm from the drawer's wall, the room's wall 4 cm farther; front part 145 mm with a rail under the first slot,
4 cm lower than the block's top; worktop 21 cm behind the block's front. Slots about 3 mm wide in the picture, 3.6 here, the blade 2 mm at its back: .8 mm to spare on either side, over 17 cm, so 1 degree of turn at most.
Guesses: depths of the slots (the first as deep as the rail is low), height of the drawer's sides (8 cm), blade's height 46 mm, weights, friction. The other knife stands in the second slot as in the video; its handle
leaves the fingers about 2 mm. The handle is heavier than the blade, so the knife comes to rest leaning on its handle by 8 degrees with its heel on the slot's floor.
What lies in the drawer besides (wrap boxes at the left wall, flat grater, tools on the right) is fixed; the drawer is fixed too (the person holds it). THE PATH IS OURS.
"""
import numpy as np

from engine.compile import mat_quat, quat_mat
from engine.materials import loose
from tools.run import SIMS

SLOT, TOP, DEEP, KERF = .016, .065, .040, .0036                      # as in models/night_n17.py: the leftmost cut, the block's top, its depth and width
GRIP = np.array([0, -.098, -.008])                       # the middle of the pads on the knife
hand = np.load(SIMS/'knife_in_drawer_block/knife_in_drawer_block.npz')['initial_hand']
R = quat_mat(hand[3:7])                                  # jaws along x, fingers down: the knife's own axes but for the turn
K = R @ np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1.]])

scene = dict(
    title="Put the chef's knife, edge down, into the leftmost long slot of the wooden knife block in the open drawer, all the way in, and let go of it",
    task='hdepic_P05-20240427-143353_1078', exposure=.6, holding=.0170, floor=-.765,
    objects=[
        dict(name='knife', model='chef_knife', at=(hand[:3]-K @ GRIP).tolist(), quat=mat_quat(K).tolist(), **loose('plastic', .21), dense=dict(knife_steel=7.8, knife_black=2.5, knife_band=2.5)),
        dict(name='bread_knife', model='bread_knife', at=[.047, -.004, .0572], **loose('plastic', .11), dense=dict(knife_steel=7.8, knife_black=1.3)),
        dict(name='block', model='knife_block', at=[0, 0, .0001]),
        dict(name='drawer', model='knife_drawer', at=[0, 0, 0]),
        dict(name='room', model=('loft', dict(x0=-.131, x1=2.4, y0=-2.6, y1=1.6, floor='grey', back='white', left='white')), at=[0, 0, -.765]),
    ],
    views=[dict(eye=(.45, -.45, .65), target=(.02, .02, .05), fov=45), dict(eye=(.10, .55, .75), target=(.05, .0, .05), fov=45)],
)


def success(r):
    p = r.points('knife')                                # corners, z above the drawer's floor
    k = r.local(p, 'knife')
    blade = p[(k[:, 1] > .008) & (k[:, 2] < .001)]       # without the neck, which stands in front of the block
    heel = p[(k[:, 1] > -.001) & (k[:, 1] < .012) & (k[:, 2] < -.040)]
    q = r.points('bread_knife')
    return dict(in_the_leftmost_slot=np.abs(blade[:, 0]-SLOT).max() < KERF/2+.0007, all_the_way_in=heel[:, 2].min() < TOP-DEEP+.005 and r.tilt('knife') < 13, behind_the_front=-.012 < heel[:, 1].mean() < .030,
                released=np.linalg.norm(r.points('knife', 'hand'), axis=1).min() > .03, still=r.speed('knife') < .03, other_knife_stays=np.linalg.norm(r.track('bread_knife')[-1]-r.track('bread_knife')[0]) < .03 and np.abs(q[q[:, 1] > .02][:, 0]-.047).max() < .006,
                heel_mm=1e3*heel[:, 2].min(), highest_mm=1e3*blade[:, 2].max(), aside_mm=1e3*(blade[:, 0].mean()-SLOT))
