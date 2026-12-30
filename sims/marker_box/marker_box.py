"""Source: https://huggingface.co/datasets/simple-world-lab/HiFi-UMI-2K/resolve/main/chunk-0085/part-0000/videos/observation.images.head_main/chunk-000/file-000.mp4#t=1521.600,1535.040 | 1521.600–1535.040 s | Licence: CC BY 4.0

Pick up the whiteboard marker and put it back into its box. Recording: hifi2_pick_up_and_put_back_the_whiteboard_marker_from_the_box.

The box is a small white cup on a whiteboard with a black and a blue marker in it. The jaws take the black one by its end at 4.3 s, pull it out,
show it and lower it back; at 9.6 s they let go and it falls against the right side of the rim. Cup, board and markers were clicked
in the wrist video with a camera fitted to the hand path. How far the markers reach down into the cup is a guess from their length.
The whole board stands 20 mm nearer than clicked, so that the pads and not the bare tips reach the marker, as in the video.
"""
import numpy as np

YAW, ORIGIN = 27.6, (-.0193, .3068)                        # a point on the board
CUP, FLOOR = .0232, .0031                                  # the cup's middle along the board, its floor


def at(x, y, z=0.):
    """x along the board, y out of it towards the hand."""
    a = np.radians(YAW)
    return [ORIGIN[0]+x*np.cos(a)+y*np.sin(a), ORIGIN[1]+x*np.sin(a)-y*np.cos(a), z]


def pen(x0, y0, x1, y1, length, r=.0098):
    """A marker whose lower end stands at x0, y0 and which leans towards x1, y1."""
    flat = np.hypot(x1-x0, y1-y0)
    s = flat/length
    z0 = FLOOR+r*.72*s+.0004
    a, b = np.array(at(x0, y0, z0)), np.array(at(x1, y1, z0+length*np.sqrt(1-s*s)))
    d = (b-a)/np.linalg.norm(b-a)
    q = np.array([-d[1], d[0], 0, 1+d[2]])
    return dict(at=((a+b)/2).tolist(), quat=(q/np.linalg.norm(q)).tolist())


def flat(turn):
    """The eraser on the board: long side level, felt outwards."""
    a, b = np.radians(YAW)/2, np.radians(90+turn)/2
    return [-np.sin(a)*np.sin(b), np.cos(a)*np.sin(b), np.sin(a)*np.cos(b), np.cos(a)*np.cos(b)]


scene = dict(
    title='Pick up the black whiteboard marker and put it back in the white cup', task='hifi2_pick_up_and_put_back_the_whiteboard_marker_from_the_box', exposure=1.15,
    objects=[
        dict(name='marker', model=('board_marker', dict(length=.136)), mass=.020, friction=.5, **pen(.043, .016, .001, .067, .136)),
        dict(name='blue_marker', model=('board_marker', dict(rgb=(.04, .22, .72), tag='blue', length=.136)), mass=.020, friction=.5, **pen(.0015, .0425, .003, .014, .136)),
        dict(name='cup', model='marker_cup', at=at(CUP, .0008), yaw=YAW, friction=.5),
        dict(name='board', model=('wheeled_board', dict(x0=-1.05, x1=.205, height=1.0, floor=-.73, rail=.088)), at=at(0, 0, -.039), yaw=YAW),
        dict(name='eraser', model='board_eraser', at=at(-.050, .0155, .363), quat=flat(-14)),
        dict(name='chair', model='chair', at=at(.95, -1.3, -.769), yaw=YAW+150),
        dict(name='room', model=('storage_hall', dict(x0=-2.4, x1=2.6, y0=-2.4, y1=2.6)), at=at(0, 0, -.029), yaw=YAW),
    ],
    views=[dict(eye=(.40, -.16, .42), target=(.03, .28, .08), fov=48), dict(eye=(-.22, -.02, .44), target=(.03, .27, .08), fov=44)],
)


def success(r):
    p, up = r.points('marker', 'cup'), r.track('marker')[:, 2]

    def inside(p):
        low = p[p[:, 2] < .03]
        return len(low) > 0 and np.abs(low[:, 0]).max() < .038 and low[:, 1].min() > -.071 and low[:, 1].max() < .002 and -.002 < p[:, 2].min() < .012
    return dict(in_cup=inside(p), was_lifted=up.max()-up[0] > .08,
                other_in_cup=inside(r.points('blue_marker', 'cup')), still=r.speed('marker') < .02,
                released=r.distance('hand', 'marker') > .08)
