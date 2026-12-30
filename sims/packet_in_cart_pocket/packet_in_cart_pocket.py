"""Source: https://huggingface.co/datasets/simple-world-lab/HiFi-UMI-2K/resolve/main/chunk-0389/part-0000/videos/observation.images.head_main/chunk-000/file-000.mp4#t=2938.040,2949.000 | 2938.040–2949.000 s | Licence: CC BY 4.0

HiFi-UMI-2K 0389_296 4–9.6 s CC BY 4.0.
Head 640x512 t4.2: open upper left pocket ~66 px of ~160 px panel at
same row, item ~51 px across t6.8. Upper right and two rows below occupied.
Scaled from estimated 120 mm bag mouth. Single hand after handoff.
STAND-IN: rigid packet, backing, stitched base and neighbouring filled pockets.
Denim stands in for canvas. Estimated 17 mm side gussets.
"""
import numpy as np
from engine.soft import grid

flat, faces = grid((.153, .111), .0085)
u, v = flat.T
# Each gusset is two 8.5 mm strips, with both long seams and the bottom pinned.
u = np.sign(u)*np.interp(abs(u), [0,.0595,.0765], [0,.061,.078])
p = np.stack([-.067+np.clip(u, -.061, .061),
              -.001-np.minimum(.017, .078-abs(u)), .3875+v], axis=1)
pins = np.where((abs(u) > .0779) | (v < -.0554))[0]
scene = dict(
    task='hifi4_take_items_from_the_small_linen_cart_pocket_and_put_them_back__0389_296',
    exposure=.85, holding=.0061,
    title='Put the blue packet back into the empty upper left pocket of the brown cart organizer and let go.',
    objects=[dict(name='packet', model='blue_linen_packet', at=[-.067, -.154, .451], mass=.018, friction=.43),
             dict(name='cart', model='linen_trolley', at=[0, 0, 0]),
             dict(name='floor', model='ivory_workbench', at=[0, 0, 0])],
    sheets=[dict(name='pouch', stuff='denim', net=(p, faces), pins=pins,
                 start=p, colour=(.14, .055, .022))],
    views=[dict(eye=(.044, -.68, .655), target=(-.023, -.06, .398), fov=54),
           dict(eye=(-.39, -.47, .599), target=(-.072, -.052, .421), fov=53)])


def success(r):
    packet = r.points('packet')
    front = r.sheet('pouch').p
    M, center = r.frame('packet')
    def behind(q):
        near = front[(abs(front[:, 0]-q[0]) < .011) & (abs(front[:, 2]-q[2]) < .011)]
        return bool(len(near)) and np.median(near[:, 1]) < q[1] < 0
    return dict(in_pocket=all(behind(center+x*M[:,0]) for x in (-.035,0,.035)),
                inside=np.all(abs(packet[:, 0]+.067) < .062) and packet[:,2].min()>.330 and center[2]<.428,
                released=np.linalg.norm(r.frame('hand')[1]-center)>.079,
                still=r.speed('packet') < .025)
