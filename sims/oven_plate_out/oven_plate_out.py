"""Source: https://huggingface.co/datasets/simple-world-lab/HiFi-UMI-2K/resolve/main/chunk-0260/part-0000/videos/observation.images.head_main/chunk-000/file-000.mp4#t=15996.840,16018.160 | 15996.840–16018.160 s | Licence: CC BY 4.0

HiFi-UMI-2K take_out_the_turntable__0260_790 (CC BY 4.0), right glove.
Fit at native 640 x 512 using shared camera calibration, tip (314,326), wrist
poses at frames 201:452:50. Both right corners and the two latch holes, left
corner at 351, spindle in the last three. 259.9 x 167.6 opening, 140.5 back
to spindle, yaw 13.32 degrees. Side play about 2.5 mm with the 255 mm plate
measured in glass_on_hub (arc at 171 consistent to several mm). On frame 201
at rows 244, 287, 320 the visible raised edge and lower trace are ~22–24 px
apart, 12–13 mm along vertical rays at the same depth, uncertain by several
mm through the clear glass. Reuse that plate's 12.5 mm outer lip, 4.5 mm
glass and centre feet. The hidden underside and actual finger clearance are
uncertain. Three spokes, roller radii from the axis ~89–96 mm in 401/451.
Shell, desk and door simplified, hidden drive profile, mass and friction
estimated. Unchanged glove replay leaves plate seated when the filmed hand
pulls it out. At 12.5 s the glove centre is still 18 mm outside the
opening, and by 13.5 s the hand has withdrawn 74 mm without the plate.
The model's pads miss the rim on the approach to the sill.

Our Franka path nudges the plate forward, draws the rim over the sill,
slides the tilted plate to the desk edge, then grips it deeper to lift
and place it. Passes with 10 s rests between these four moves (1.65,
4.75 and 7.06 s). A harder test that also stops during the grips fails.
No lost contacts. Idle, 0/32 random and a 25 mm offset all fail.
"""
import numpy as np
from engine.materials import loose

MOUTH = np.array([-.089,.1466])
YAW = 13.32
C,S = np.cos(np.deg2rad(YAW)),np.sin(np.deg2rad(YAW))
ROT = np.array([[C,-S,0],[S,C,0],[0,0,1.]])
def at(x,y,z):
    return (ROT @ [x,y,z]+[*MOUTH,0]).tolist()


scene = dict(title='Take the glass turntable out of the microwave and lay it flat, right side up, on top of the microwave. Let go.',
             task='hifi4_take_out_the_turntable__0260_790',exposure=.5,
             objects=[
                 dict(name='plate',model='clear_glass_plate',at=at(0,.140,.0442),yaw=YAW+30,**loose('glass',.60)),
                 dict(name='ring',model='turntable_carriage',at=at(0,.140,.0301),yaw=YAW-30,**loose('plastic',.025),
                      joints={f'wheel_{k}':dict(mass=.0013,friction=.0008,damping=.0001) for k in range(3)}),
                 dict(name='oven',model='oven',at=at(0,0,0),yaw=YAW),
                 dict(name='desk',model='fridge_desk',at=at(-.23,-.32,0),yaw=YAW),
                 dict(name='room',model='piggy_room',at=[0,0,.07])],
             views=[dict(eye=at(.35,-.69,.46),target=at(0,.07,.16),fov=49),
                    dict(eye=at(.04,-.55,.72),target=at(0,.08,.17),fov=54)])


def success(r):
    p = r.points('plate','oven')
    x,y,z = r.local(r.frame('plate')[1],'oven')
    # The three feet under the centre must rest on the steel top.
    return dict(on_top=-.13<x<.258 and .02<y<.31 and abs(p[:,2].min()-.247)<.002,
                flat=r.tilt('plate')<3,still=r.speed('plate')<.02,
                released=np.linalg.norm(r.points('plate','hand'),axis=1).min()>.03)
