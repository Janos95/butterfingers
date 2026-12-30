"""Source: https://huggingface.co/datasets/simple-world-lab/HiFi-UMI-2K/resolve/main/chunk-0104/part-0000/videos/observation.images.head_main/chunk-000/file-000.mp4#t=17842.560,17856.280 | 17842.560–17856.280 s | Licence: CC BY 4.0

Put the shelf grid back onto its ledges in the small refrigerator. Recording: hifi4_put_in_the_refrigerator_tray__0104_1114.

The hand holds the grid (35 x 14 cm, 6 mm thick) by its front edge from the start, carries it level into the open refrigerator, slides both its sides into the slots of the side walls (from about 5 s)
as far as they go (8.9 s), lets go at 9.1 s and draws back.

Measured by one fit of head camera, wrist camera and hand path (2.2 pixels): grid 352 x 144 mm (+-5, +-3), 5.8 mm thick by the jaws' gap; between the side walls 340 mm, between the backs of their slots 359 mm,
slots 10.5 mm high, one every 36 mm. So 3.5 mm to spare on either side, 4.7 mm in height, and 6 mm of each side lie on a ledge. Weights and friction are guesses. The refrigerator is the one of tray_out,
measured again here.

THE PATH IS OURS from 2.0 s on, not the recorded one: there the grid is tilted by 2 to 3 degrees when it enters the slots, which the soft pads of the glove allowed; in stiff jaws it jams.
The hand holds the grid 37 mm nearer to its front edge than the recorded one, because the Franka has no room for more between pads and palm.
"""
import numpy as np

from engine.compile import mat_quat, quat_mat
from tools.run import SIMS

SILL, LEDGE, PITCH, TALL = .041, .2085, .036, .0105       # as in models/fridge_shelves.py
YAW, FRONT = 11.6, np.array([.0359, .3575])              # direction of the refrigerator, middle of its opening's lower edge
TURN, ALONG, DEEP, THICK = .38, .0062, .022, .0058       # how the grid lies in the hand: turned in its plane (rad), pads beside its middle and behind its front edge, m
hand = np.load(SIMS/'grid_on_ledges/grid_on_ledges.npz')['initial_hand']
H, c, s = quat_mat(hand[3:7]), np.cos(TURN), np.sin(TURN)
right, back = np.array([0, c, s]), np.array([0, s, -c])  # the grid's axes, in the hand


def at(x, y, z=0.):                                      # a place given in the refrigerator's frame
    a = np.radians(YAW)
    return [float(FRONT[0]+np.cos(a)*x-np.sin(a)*y), float(FRONT[1]+np.sin(a)*x+np.cos(a)*y), z]

S, C = np.sin(np.radians(YAW)), np.cos(np.radians(YAW))

scene = dict(
    title='Fit the white shelf grid fully inside the small refrigerator with both sides resting on the ledges. Let go and leave the bottle where it is.',
    task='hifi4_put_in_the_refrigerator_tray__0104_1114', exposure=.6, holding=.0070,
    objects=[
        dict(name='grid', model='white_grid', at=(hand[:3]+H@(np.array([THICK/2, 0, 0])-ALONG*right-DEEP*back)).tolist(), quat=mat_quat(H@np.column_stack([right, back, [-1, 0, 0]])).tolist(),
             mass=.125, friction=.25, roll=.0005),
        dict(name='fridge', model='black_fridge', at=at(0, 0), yaw=YAW),
        dict(name='cola', model='cola', at=at(.106, .165, SILL+.0327), quat=mat_quat(np.array([[S, 0, -C], [-C, 0, -S], [0, 1, 0]])).tolist(),
             mass=.55, friction=.25, roll=.0005),
        dict(name='table', model='white_table', at=at(-.292, -.2265), yaw=YAW+3.7),
        dict(name='chair', model='shell_chair', at=at(-.62, -.02, -.74), yaw=YAW+75),
        dict(name='brown_chair', model='side_chair', at=at(.80, .15, -.74), yaw=YAW+150),
        dict(name='bench', model='slat_bench', at=at(-1.35, .55, -.74), yaw=YAW+95),
        dict(name='room', model=('loft', dict(x0=-2.2, x1=2.4, y0=-2.6, y1=1.6, floor='grey', back='white', left='white')), at=at(0, 0, -.74), yaw=YAW),
    ],
    views=[dict(eye=(.55, -.55, .75), target=(.02, .30, .20), fov=55), dict(eye=(-.45, -.45, .62), target=(.04, .34, .20), fov=52)],
)

def success(r):
    p = r.points('grid', 'fridge')
    side = [p[p[:, 0]*s > .160] for s in (-1, 1)]        # the strips that lie on the ledges
    on = [any(len(q) and -.002 < q[:, 2].min()-(SILL+LEDGE+k*PITCH) < .0025 and q[:, 2].max() < SILL+LEDGE+k*PITCH+TALL+.001 for q in [side[0]]) and
          any(len(q) and -.002 < q[:, 2].min()-(SILL+LEDGE+k*PITCH) < .0025 and q[:, 2].max() < SILL+LEDGE+k*PITCH+TALL+.001 for q in [side[1]]) for k in (-1, 0, 1, 2)]
    a, b = r.track('cola')[0][:3], r.track('cola')[-1][:3]
    return dict(on_ledges=any(on), all_the_way_in=p[:, 1].min() > 0, bottle_stays=np.linalg.norm(a-b) < .06, still=r.speed('grid') < .03,
                released=np.linalg.norm(r.points('grid', 'hand'), axis=1).min() > .03, front_mm=1e3*p[:, 1].min(), left_mm=1e3*(side[0][:, 2].min()-SILL) if len(side[0]) else 0.,
                right_mm=1e3*(side[1][:, 2].min()-SILL) if len(side[1]) else 0.)
