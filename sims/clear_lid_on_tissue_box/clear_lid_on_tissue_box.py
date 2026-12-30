"""Source: https://huggingface.co/datasets/simple-world-lab/HiFi-UMI-2K/resolve/main/chunk-0394/part-0000/videos/observation.images.head_main/chunk-000/file-000.mp4#t=17091.840,17099.520 | 17091.840–17099.520 s | Licence: CC BY 4.0

Lay the clear lid into the open front compartment of the tissue box. Recording: hifi4_close_the_tissue_box__0394_1122, left hand, 0 to 11 s.

In the video the lid lies on the table right of the box. The hand takes it by the thin upright grip on its top, carries it over, turns it to the box and lets it down into the front
compartment, where it comes to lie on a ledge just under the rim.

Measured: the box from 70 clicks in 8 wrist frames (1.5 px): rim 204 x 139 mm (4 mm), corners 27 mm, 126 mm high, which the hand's path confirms (it lifts the lid by 122 mm); long divider 12.5 mm
behind the middle, a cross wall behind it. The lid 201 x 76 mm with its place at the start; its grip 107 mm long. Grip 2 to 2.5 mm thick (5 px beside the jaws, which stand .7 mm wider than empty),
plate and walls 2 to 3 mm. All of it is stiff: no frame shows a bend. The lid has two round corners in front and two square ones at the divider, so it fits one way round only. The white stripes
on it are the lamps' light on ribs along its length, no slots.
Guessed: the ledge (it cannot be seen in the open box; here 2.4 mm wide), the play of .9 mm on each side, the weights, how deep the front hollow is, and within 3 to 5 cm the places of lamp, cord and
cloth. The room is another one of ours, with a brick wall; the real one is a white office. The box in the video lets a little light through, ours does not.
Path: our own, with the same arm. The recorded hand takes the grip askew and only by its upper edge: soft glove tips hold that, our stiff jaws slide off (0 of 128 with the lid moved by up to 12 mm).
"""
import numpy as np

from engine.materials import loose

BOX, TURN = (-.250, .195), 20.4                          # middle and turn of the box
u, v = (np.array([np.cos(np.radians(TURN+a)), np.sin(np.radians(TURN+a))]) for a in (0, 90))


def by_box(x, y, z=0.):
    """A place seen from the middle of the box, x along its long side, y away from the person."""
    return [*(np.array(BOX)+x*u+y*v).round(4).tolist(), z]


scene = dict(
    title='Put the clear lid, with its upright grip on top, into the long open compartment of the white tissue box, so that it lies flat inside the rim all round',
    task='hifi4_close_the_tissue_box__0394_1122', exposure=.3, clearance=.9,
    objects=[
        dict(name='lid', model='bathroom_clear_lid', at=[-.0393, .2034, .0002], yaw=-61.5, **loose('plastic', .045)),
        dict(name='box', model='pale_tissue_box', at=[*BOX, .0002], yaw=TURN, **loose('plastic', .34)),
        dict(name='flowers', model='sunflower_pot', at=by_box(.012, .161, .0002), yaw=TURN+10, **loose('glaze', .45)),
        dict(name='table', model='round_yellow_table', at=[-.19, .35, 0], yaw=30),
        dict(name='lamp', model='black_ring_lamp', at=by_box(.02, .335), yaw=200),
        dict(name='cord', model='cord_coil', at=by_box(-.150, .300), yaw=80),
        dict(name='cloth', model=('pouch', dict(size=(.125, .115, .016), rgb=(.02, .22, .62))), at=by_box(-.225, .070), yaw=TURN+8),
        dict(name='room', model=('brick_office', dict(x0=-3.2, x1=3.0, y0=-3.0, y1=3.4)), at=[-.2, .3, 0], yaw=TURN),
    ],
    views=[dict(eye=(-.36, -.42, .52), target=(-.18, .20, .05), fov=50), dict(eye=(.28, -.20, .38), target=(-.18, .22, .05), fov=48)],
)


RIM, SHELF = .1250, .1200                                # of the box over the table; the ledge that the lid lies on is 5 mm lower
CORNERS = np.array([(x, y, 0) for x in (-.080, .080) for y in (-.036, .036)]+[(x, y, 0) for x in (-.097, .097) for y in (-.012, .036)])     # of the lid's underside


def demo():
    """Our own path: take the grip across, straight from above; lift, turn, lower onto the ledge, let go."""
    from tools.run import path
    LID, HIGH = scene['objects'][0], .0128               # the hand's middle over the lid's underside: the tips end 1.4 mm over the plate
    HOLD = .0014                                         # the jaws' width while they hold the grip, which is 2.4 mm thick
    lid0, turn0, lid1 = np.array(LID['at'][:2]), LID['yaw'], np.array(by_box(0, -.0283)[:2])

    def key(t, xy, turn, z, gap):
        """The hand where it holds a lid that lies at xy, turned by `turn`, its underside at z."""
        c, s = np.cos(np.radians(turn)), np.sin(np.radians(turn))
        a, b = np.array([c, s, 0]), np.array([-s, c, 0])                                  # along and across the lid
        return t, np.array([*xy, z+HIGH])-.0155*b, np.stack([-b, a, [0, 0, 1.]], 1), gap
    return path([key(0, lid0, turn0, .10, .040), key(.8, lid0, turn0, .02, .040), key(1.4, lid0, turn0, 0, .040), key(1.7, lid0, turn0, 0, .040), key(2.2, lid0, turn0, 0, HOLD), key(2.6, lid0, turn0, 0, HOLD),
                 key(3.6, lid0, turn0, .15, HOLD), key(5.6, lid1, TURN, .16, HOLD), key(6.6, lid1, TURN, SHELF+.012, HOLD), key(7.6, lid1, TURN, SHELF+.0004, HOLD), key(8.0, lid1, TURN, SHELF+.0004, HOLD),
                 key(8.4, lid1, TURN, SHELF+.0004, .012), key(8.8, lid1, TURN, SHELF+.0004, .012), key(9.2, lid1, TURN, SHELF+.030, .012), key(9.8, lid1, TURN, .22, .040), key(10.8, lid1, TURN, .22, .040)])


def success(r):
    (R, t), (B, b) = r.frame('lid'), r.frame('box')
    low = ((CORNERS @ R.T+t-b) @ B)[:, 2]                # how high the lid's underside is in the box, near its edges and corners
    mid = (t-b) @ B-[0, -.0283, SHELF]                   # beside its place in the compartment, which holds it to 1 mm
    near = np.linalg.norm(r.points('lid')-r.frame('hand')[1], axis=1).min()
    return dict(in_compartment=np.hypot(*mid[:2]) < .012, inside_the_rim=low.max() < SHELF+.0022 and low.min() > SHELF-.0022, grip_up=(R @ [0, 0, 1])[2] > .98, box_stands=r.tilt('box') < 2 and abs(b[2]) < .003,
                flowers_stand=r.tilt('flowers') < 10 and np.linalg.norm(r.track('flowers')[-1]-r.track('flowers')[0]) < .06, still=r.speed('lid') < .02, released=near > .03,
                highest_mm=float(1e3*(low.max()-SHELF)), lowest_mm=float(1e3*(low.min()-SHELF)))
