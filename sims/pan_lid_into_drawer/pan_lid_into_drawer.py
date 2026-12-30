"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/TRI/success/2024-02-08/Thu_Feb__8_15%3A00%3A44_2024/recordings/MP4/20252535.mp4 | 0–3.233 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Take the glass lid off the saucepan and lay it into the open drawer. Recording: DROID TRI+52ca9b6a+2024-02-08-15h-00m-44s (a person teleoperates a Franka, CC-BY 4.0).

The narrow white kitchen by the garden door. The hand takes the steel bridge on the lid (6.2 s), lifts the lid out of the pan beside the sink, carries it 60 cm along the counter and lays it down in the top drawer, which stands 32 cm open, on what lies there (12.6 s).
Cameras as in the other recordings from this cart (the arm's outline fits to 1 or 2 pixels). Pan, lid, drawer and its boards measured in both room cameras, to 3 mm or better; what lies in the drawer to 1 or 2 cm.
Guessed: weights (lid 400 g, pan 850 g). Not as real: the glass is opaque. The drawer and all in it are fast."""
from engine.materials import loose
from models.scenes.narrow_counter import Narrow, clear

NAME = 'pan_lid_into_drawer'
k = Narrow(NAME)

scene = k.scene('Take the lid off the pan and put it in the open top drawer', [
    dict(name='lid', model='glass_pan_lid', at=k.at(-.226, .7215, .1129), yaw=3., **loose('metal', .40)),
    dict(name='pan', model='steel_pan', at=k.at(-.226, .7215, .0004), yaw=180.3, **loose('metal', .85)),
], .0124, unit=dict(first=.324, out=0., load=None), counter=dict(bowl=(-.398, .514), fruit=False, jug=None, pail=(-.460, .270, 14), pot=None, peeler=False, shaker=(-.292, .097)), then=dict(seconds=1.5, move=(0, 0, 0)))


def success(r):
    return dict(in_drawer=k.in_first(r, 'lid'), put_down=r.falls('lid') < 1., still=r.speed('lid', last=.3) < .03, hand_clear=clear(r, 'lid') > .03, lift_mm=1e3*(r.track('lid')[:, 2].max()-r.track('lid')[0, 2]))
