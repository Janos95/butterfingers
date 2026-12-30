"""Source: https://peertube.makotoworkshop.org/videos/watch/f0b39a9a-c70a-44b8-9eb7-ec706e553290 | 646–662 s | Licence: CC BY

Fit the inside of a small game controller: white frame, six clear switches, black top plate. PeerTube, Makoto Workshop, "Pocket SDVX Pico", 646 to 662 s (CC BY).

A CHAIN of eight pieces.
In the film: the white printed frame is laid loose over the board, the switches are pushed one by one through its square holes until their pins are in the board, then the black plate is laid into the yellow rim.
What matters: a switch goes home only one way round, with its five pins over the board's five holes. Turned by half a turn it stands in the same square hole on its two contact pins, 3.3 mm too high; the frame lies loose, a millimetre beside it
keeps every switch as high; and the black plate lies down flat over all of it, its windows are wide.
Gaps (radius): .075 mm thick pin, .065 mm side pins, .75 mm contact pins, .07 mm body in the frame's hole; .5 mm plate in the rim.
HIDDEN: pins and holes, under the switch and the frame.
Measured: places of the keys and knobs through one picture, fitted to the 19.05 mm grid of the keys and the 2.54 mm grid of the computer module (1 pixel = .2 mm off at most); the switch from the maker's drawing (MX size); outlines of frame and plate from the same picture.
GUESSED: heights of the frame's walls (8), rim (11) and shafts (20), thickness of the plate (1.6), weights, frictions.
STAND-IN: the controller is fixed on the mat (in the film a hand holds it); switches milky grey instead of clear; no springs in the sockets and no clips in the frame, so the switches go in with little force; the stem of a switch does not move;
contact pins round and 1.5 mm thick; the frame's floor .1 mm under the switches' rims; the start switch is in place already; where the pieces lie at the start is ours (outside the picture in the film). Left out: screws, clear cover, knobs, all writing.
Tried: frame .3 mm and switches .2 mm off still find their way; the frame 1.8 mm or the switches 1.2 mm off leave one switch or more 3 to 5 mm too high, as does a switch turned by half a turn; the plate lies flat all the same.
PATH: our own, 48 s (the film shows bare hands): frame by its middle bar; each switch by its flat rim, let go when its body is in the frame's hole and pushed down with closed fingers; at the two lower holes the finger beside the yellow rim
stays where it is and the other opens; plate by the narrow bar between its two middle windows, let go 4 mm over the rim and pressed down at two places.
"""
import numpy as np

from engine.materials import loose

c, s = np.cos, np.sin
KEYS = dict(a=(-50., 0.), b=(-16.67, 0.), c=(16.67, 0.), d=(50., 0.), l=(-33.34, -37.8), r=(33.34, -37.8))       # where the six switches go, mm
WALL = 8.                                                # the plate lies on the frame's walls
SWITCHES = [(-.066, -.106, 25.), (-.030, -.118, 170.), (.004, -.100, -80.), (.040, -.116, 5.), (.076, -.103, 200.), (.112, -.117, 95.)]          # where the six loose switches stand on the mat, and how they are turned
turn = lambda deg: [0., 0., float(s(np.radians(deg)/2)), float(c(np.radians(deg)/2))]
scene = dict(
    title='The open game controller with the yellow rim is put together: the cream-white frame lies flat on the white circuit board, in each of its six square holes sits one of the grey switches, all the way down with all its pins in the holes of the board, and the black plate lies flat inside the yellow rim over the frame', task='key_frame_pad', exposure=.6, clearance=.3,
    objects=[
        dict(name='mat', model='switch_mat', at=[0, 0, -.007]),
        dict(name='pad', model='switch_pad', at=[0, 0, 0]),
        dict(name='frame', model='switch_frame', at=[-.200, .030, -.0069], quat=turn(80.), **loose('plastic', .036)),
        *[dict(name=f'switch_{i+1}', model='switch_switch', at=[x, y, -.007+.0034], quat=turn(a), **loose('plastic', .0022)) for i, (x, y, a) in enumerate(SWITCHES)],
        dict(name='plate', model='switch_plate', at=[.020, .166, -.0069], quat=turn(-8.), **loose('plastic', .075)),
        dict(name='room', model=('loft', dict(x0=-2.2, x1=2.2, y0=-2.4, y1=1.6, floor='planks', back='white', left='white')), at=[0, 0, -.79]),
    ],
    views=[dict(eye=(.02, -.39, .39), target=(-.08, .04, 0), fov=45), dict(eye=(.0, -.16, .13), target=(.0, .0, 0), fov=50)],
)


def success(r):
    out = {}; free = [f'switch_{i}' for i in range(1, 7)]; P = {k: r.frame(k) for k in free}
    for k, (x, y) in KEYS.items():                       # a switch stands in this place, all its pins through the board: its underside on the board
        out['switch_'+k] = any(np.hypot(p[0]-x/1e3, p[1]-y/1e3) < .001 and abs(p[2]) < .0006 and R[2, 2] > .9995 for R, p in P.values())
    R, p = r.frame('frame'); out['frame_flat'] = bool(np.hypot(p[0], p[1]) < .002 and p[2] < .0008 and R[2, 2] > .9999)
    R, p = r.frame('plate'); out['plate_flat'] = bool(abs(p[0]) < .0025 and abs(p[1]) < .0025 and abs(p[2]-WALL/1e3) < .0008 and R[2, 2] > .9999)
    return dict(**out, still=bool(max(r.speed(k) for k in (*free, 'frame', 'plate')) < .01), released=bool(r.released(*free, 'frame', 'plate', hands=('hand',), clearance=.01)))
