"""Source: https://huggingface.co/datasets/zhicao/EgoForce (dataset) | 1–116 s | Licence: CC BY-NC 4.0

Wooden peg toy: thread 16 pieces past the side pins of four posts, four on each post.

Recording: EgoForce, LYH_0213_E_09/recording_000, 1 to 116 s (huggingface.co/datasets/zhicao/EgoForce), CC BY-NC 4.0, non-commercial. A person in gloves takes the 16 loose pieces one by one and fills the four posts; the film uses both hands, here one arm does it.

What makes it hard: a chain of 16 equal parts, and each has to pass its post. A post carries as many pins as its pieces have slots, but the pins stand at different heights and angles: a piece goes past the upper pins turned one way, must then
be turned by 34 to 52 degrees between the pins and only so falls past the lower ones (the circles go straight down). A piece that is let go too early hangs on the low pin, leaning, 12 mm or more over the pile; the next ones lie on it and hide the pin, and
everything above has to come off again. Slots leave .9 mm on either side of a pin, the free height between the pins is 4 to 10 mm more than a piece is thick.

Sizes: read from the wrist film against the glove (a circle taken as 38 mm across, so all within about 10 %): post 11 mm, pin 3.6 mm thick and 5.9 mm long, piece 8.4 mm, slot 5.3 mm, eye 13.3 mm, posts 56 mm apart. Board 103 g, piece 5 g (guessed from the volume).
STAND-IN: angles and heights of the pins are ours, the film hides them in part (seen: different heights on one post); places of the loose pieces are ours, spread so that the open jaws fit round each; the laptop on the desk is left out.
At reset, doing nothing fails; the path (104 s) passes, also with 18 rests of 10 s and with 60 s each at six moments (held between the pins of three and of four, turned, in the air, half way, finished); .5 and 1 mm aside at every post passes in 4 of 4, 2 and 3 mm aside
fails in 4 of 4, 25 mm fails; one piece left unturned fails in 3 of 3 (the aside ones with ten times finer steps than now). An unturned piece pressed down as far as the hand goes never gets past a pin (36 presses, ordinary and ten times finer steps). No contact lost.
The path is ours; the player's outside camera is placed by hand.
"""
import numpy as np
from engine.materials import loose

POSTS = [(-.028,.028,[(63,0)]),
         (-.028,-.028,[(66,155),(44,15)]),
         (.028,.028,[(68,22),(62,142),(43,210)]),
         (.028,-.028,[(69,17),(63,197),(47,141),(42,321)])]
BOARD = [.457,-.065,.00008]
PIECES = [  # name, shape = number of slots, colour, place, turn
          ('green_circle',1,0,0.576,0.136,-40),
          ('yellow_circle',1,1,0.345,0.128,-34),
          ('blue_circle',1,2,0.421,0.133,33),
          ('red_circle',1,3,0.642,0.209,-2),
          ('green_rectangle',2,0,0.610,-0.116,-1),
          ('yellow_rectangle',2,1,0.295,-0.120,3),
          ('blue_rectangle',2,2,0.648,0.139,-37),
          ('red_rectangle',2,3,0.602,-0.028,5),
          ('green_triangle',3,0,0.270,0.127,27),
          ('yellow_triangle',3,1,0.496,0.060,39),
          ('blue_triangle',3,2,0.286,-0.027,30),
          ('red_triangle',3,3,0.279,0.058,3),
          ('green_square',4,0,0.272,0.217,-15),
          ('yellow_square',4,1,0.650,0.050,21),
          ('blue_square',4,2,0.345,0.209,6),
          ('red_square',4,3,0.497,0.211,1)]
SHAPES = "circle rectangle triangle square".split()

scene = dict(task='wooden_keys', title='Put the four circles on the post with one pin, the four rectangles on the post with two pins, the four triangles on the post with three pins and the four squares on the post with four pins. In the end all pieces on each post lie flat on each other below the pins, the lowest flat on the wooden base',
             physics=dict(fixed_steps=1),                        # no close fit here (.9 mm a side): the ten times finer steps are not needed and made a jam ten times slower
             hands=1, head=[.45,-.50,.40],
             objects=[dict(name='board',model='wooden_keys_key_board',at=BOARD,**loose('wood',.103)),
                      *[dict(name=n,model=('key_piece',dict(kind=k,colour=c)),at=[x,sy,.00008],yaw=y,**loose('lacquer',.005))
                        for n,k,c,x,sy,y in PIECES],
                      dict(name='table',model='key_table',at=[0,0,0])],
             views=[dict(eye=(.45,-.50,.40),target=(.455,.03,.03),fov=45)])


def success(r):
    R, _ = r.frame('board')
    down = {}
    for k, (x, y, _) in enumerate(POSTS, 1):
        names = [n for n, i, *_ in PIECES if i == k]
        middle = np.array([r.local(r.frame(n)[1], 'board') for n in names])
        height = sorted(r.points(n, 'board')[:, 2].mean() for n in names)
        down[SHAPES[k-1]+'s'] = bool(min(abs(r.frame(n)[0][:, 2]@R[:, 2]) for n in names) > .998          # flat within 3.6 degrees
                                     and np.linalg.norm(middle[:, :2]-[x, y], axis=1).max() < .002        # round their post (play .9 mm)
                                     and np.abs(height-(.0142+.0084*np.arange(4))).max() < .0014)         # on each other without a gap
    return dict(**down, board_flat=bool(r.tilt('board') < 4),
                let_go=bool(min(np.linalg.norm(r.points(n, 'hand'), axis=1).min() for n, *_ in PIECES) > .010),
                still=bool(max(r.speed(n) for n, *_ in PIECES) < .015))
