"""Source: https://holoassist.github.io/ (dataset) | 180–199.6 s, 201.9–212.3 s | Licence: CDLA-Permissive-2.0

Get the side cover of a computer tower into place: it lies askew on the open tower, too far back. HoloAssist R209-16Nov-GraphicsCard, 180 to 199.6 s (the first try is marked as wrong there), and R137-31Aug-RAM, 201.9 to 212.3 s (CDLA-Permissive-2.0).

In both films the cover stays 1 to 2 cm short of the front at the first try, a bare strip of steel shows, and the person lifts, shifts and turns it until it goes in. We begin there: 13 mm too far back, 3 mm to the side, turned by 1 degree.
Sizes: tower 435 x 350 x 169 mm by the maker's sheet for a tower of this shape (not read off the machine), proportions of cover, handle and front strip from the pictures (+-10 mm).
Never seen, so guessed: the cover's turned-down edges (9 mm deep, 1 mm of play to the frame) and its four tabs (24 mm wide, 1 mm of play in the slots of the front). The back edge goes down only when the tabs are in: 1 mm short of it the cover stands 8 mm high at the back.
STAND-INS: tower fixed in its tray; the handle is a fixed bar, its latch does not catch, the cover stays by its weight and its tabs; the machine's inside is a dark box, seen only through the gap; bare room.
Checked: path passes, also with rests of 10 s; .5 to 3 mm off 13 of 16; nothing, always open, fist and four sloppy ways fail; hand turned by .3 degrees or 1 mm to the side of where it puts the cover: fail; overflow 0; overlap .4 mm; 217 ticks/s.
"""
import numpy as np

from engine.materials import loose

DESK = -.0142

scene = dict(
    title='Put the loose side cover properly onto the computer tower: its front edge tight against the tower\'s front and the whole cover level with it, then let go', task='tower_cover_on', exposure=1.,
    objects=[
        dict(name='cover', model='tower_cover', at=[-.013, .003, .0086], yaw=1., **loose('metal', .95)),
        dict(name='tower', model='black_tower', at=[0, 0, 0]),
        dict(name='tray', model='yellow_tray', at=[-.02, 0, 0]),
        dict(name='desk', model=('stool_assembly_table', dict(size=(1.7, 1.2), height=.60, rgb=(.12, .12, .13))), at=[-.1, 0, DESK]),
        dict(name='room', model=('loft', dict(x0=-2.4, x1=2.2, y0=-2.6, y1=1.7, floor='planks', back='white', left='white')), at=[0, 0, DESK-.60]),
    ],
    views=[dict(eye=(-.42, -.50, .62), target=(.0, 0, .13), fov=50), dict(eye=(.55, -.42, .42), target=(.06, 0, .14), fov=48)],
)


def success(r):
    R, p = r.frame('cover')
    c = np.array([[x, y, .169] for x in (-.217, .189) for y in (-.174, .174)])
    d = c@R.T+p-c
    return dict(level=np.abs(d[:, 2]).max() < .0015, at_the_front=np.abs(d[:, 0]).max() < .0015, sideways=np.abs(d[:, 1]).max() < .0025, still=r.speed('cover') < .01, let_go=np.linalg.norm(r.points('cover')-r.frame('hand')[1], axis=1).min() > .03,
                high_mm=1e3*d[:, 2].max(), back_mm=-1e3*d[:, 0].min(), side_mm=1e3*np.abs(d[:, 1]).max())
