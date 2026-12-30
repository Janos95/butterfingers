"""Source: https://huggingface.co/datasets/toloka/homer-v2 (dataset) | 465–746 s | Licence: CC BY 4.0

a chain of six steps. Press the four loose metal bars into the two empty sockets of an opened socket strip, lay the board in, put the back on. Somebody puts the strip together again that way.

Recording: HomER v2 (toloka/homer-v2, CC BY 4.0), id 745, 465 to 746 s. World: on the table under the middle of the strip, x along it, y away from the viewer.

Measured by the holes for the two pins, 20 mm apart (2.45 px/mm; +-.6 mm): strip 300 x 76, holes 9.1 x 9.6 and 47 apart, clips 8.5 x 9.0 (.3 mm to spare on either side), 9.9 deep; a bar half way in stands up to 10 mm too high and holds the back
up. Guesses: depth of the holes, .4 mm of play of the back's lip in the housing, its pegs .5 mm over seated bars and board, weights and friction.
Hidden: the bars' clips under the hand while they go in; under the back everything.
Left out: THE LEADS between the bars and to the board (in the film they are soldered on; ours pulled the light bars over), the solder, the eight screws. The film's left hand holds the housing down, here it is fixed to the table. The scene
begins in the middle of the film: the first two sockets are done, their guards are in.
THE PATH (70 s) IS OURS, found with the Franka: each bar by its middle, straight over its holes, down and let go; the board by its long sides; the back by its two long sides, let go, put straight, then pressed home at both ends with the closed fingers.
"""
import numpy as np

from engine.compile import mat_quat
from engine.materials import loose

X, PIN, TOP, RIM, BOARD, SEAT = (-.071, -.025, .021, .067), .010, .022, .026, (.1135, 0), .0220      # as in models/gripper_screw_and_meter.py
PLACES = np.array([(X[i]+s*PIN, 0, TOP) for i in (2, 3) for s in (-1, 1)])


def yaw(d): return [0, 0, float(np.sin(np.radians(d)/2)), float(np.cos(np.radians(d)/2))]


def bar(k, x, y, d): return dict(name=f'bar_{k}', model='brass_bar', at=[x, y, .0099], quat=yaw(d), **loose('metal', .010))


scene = dict(
    title='Close the socket strip: press the four loose metal bars with both of their clips all the way down into the empty holes of the two right hand sockets, lay the green board flat into the right end of the housing, parts up, and put the white back on the housing without a gap all round. Let go',
    task='socket_strip_closed', exposure=1.1,
    objects=[
        bar(1, -.085, -.095, 12.), bar(2, -.035, -.110, -20.), bar(3, .015, -.100, 35.), bar(4, .070, -.112, -6.),
        dict(name='board', model='green_board', at=[.165, -.105, .0001], quat=yaw(28.), **loose('plastic', .022)),
        dict(name='cover', model='socket_strip_cover', at=[.010, .165, .0021], quat=yaw(4.), **loose('plastic', .090)),
        dict(name='housing', model='socket_strip_body', at=[0, 0, 0]), dict(name='things', model='socket_strip_tools', at=[0, 0, 0]), dict(name='table', model='socket_strip_table', at=[0, 0, 0]),
        dict(name='room', model=('work_hall', dict(back='red_brick', y1=.62)), at=[0, 0, -.74])],
    views=[dict(eye=(.05, -.42, .46), target=(.02, .02, 0), fov=48), dict(eye=(.13, -.20, .20), target=(.06, 0, .02), fov=40)],
)


def success(r):
    out, used = {}, []
    for n in ('bar_1', 'bar_2', 'bar_3', 'bar_4'):
        R, p = r.frame(n); i = int(np.argmin(np.hypot(*(PLACES-p)[:, :2].T))); used.append(i)
        ends = [(p+R @ [0, s*.0235, 0])[2]-TOP for s in (-1, 1)]
        out[n+'_down'] = np.hypot(*(PLACES[i]-p)[:2]) < .001 and max(ends) < .0010
        out[n+'_mm'] = 1e3*max(ends)
    R, p = r.frame('board'); c = [(p+R @ [a*.0165, b*.0265, 0])[2]-SEAT for a in (-1, 1) for b in (-1, 1)]
    out.update(four_places=len(set(used)) == 4, board_flat=R[2, 2] > 0 and np.hypot(p[0]-BOARD[0], p[1]) < .0015 and max(c) < .0008, board_mm=1e3*max(c))
    R, p = r.frame('cover'); c = [p+R @ [a*.150, b*.038, 0] for a in (-1, 1) for b in (-1, 1)]
    gap = max(q[2]-RIM for q in c)
    out.update(back_on=R[2, 2] > 0 and np.hypot(*p[:2]) < .0015 and gap < .0008, gap_mm=1e3*gap)
    n = ('bar_1', 'bar_2', 'bar_3', 'bar_4', 'board', 'cover')
    return dict(out, still=max(r.speed(k) for k in n) < .03, released=min(np.linalg.norm(r.points(k, 'hand'), axis=1).min() for k in n) > .010)
