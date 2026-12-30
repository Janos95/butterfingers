"""Furniture parts of FurnitureBench: drawer box, drawer, and the bench they are put together on.

The parts are the makers' own meshes (github.com/clvrai/furniture-bench, furniture_bench/assets/furniture/mesh, MIT License, Copyright (c) 2023 CLVR lab @ KAIST: the text is in
models/furniture_bench/LICENSE and goes with every copy). They are the CAD of the printed parts, in metres; their sizes agree with the recorded films to about a millimetre.
Only the way they lie is changed: z up, origin in the middle of what stands on the table. Points were added along the faces that slide on each other or that jaws hold (`dense`).
Every part has recesses with printed AprilTags, 19.5 mm; a tag's paper is painted on the floor of its recess.
"""
from pathlib import Path

import bmesh
from mathutils import Matrix
import numpy as np
from PIL import Image, ImageDraw

from models import kit as K
from models.kit import TEX

PARTS = Path(__file__).with_name('furniture_bench')
WHITE = (.86, .86, .835)                                 # printed plastic
RECESS = .02625                                          # side of a tag's recess
# The makers' own list (furniture_bench/config.py and furniture/parts): tag -> its middle and how it is turned in the part's frame. x right, y down, z into the part
TURN = dict(back=np.eye(3), right=np.array([[0, 0, -1.], [0, 1, 0], [1, 0, 0]]), left=np.array([[0, 0, 1.], [0, 1, 0], [-1, 0, 0]]), front=np.diag([-1., 1, -1]),
            top=np.array([[1., 0, 0], [0, 0, 1], [0, -1, 0]]))
UPSIDE = np.array([[1., 0, 0], [0, 0, 1], [0, -1, 0]])   # the part's -y is up, its front (+z) looks to +y


def _tag(k):
    """The picture of tag k (family 36h11) as printed: black border, white paper round it with the cut line."""
    path = TEX/f'furniture_tag_{k:03d}.png'
    if not path.exists():
        n, one = 210, 19.5/26.25*210/8                    # 8 black cells across
        im = Image.new('RGB', (n, n), (226, 227, 228))
        d = ImageDraw.Draw(im)
        for i in range(4, n-4, 12):
            for a, b in (((i, 5), (i+6, 5)), ((i, n-6), (i+6, n-6)), ((5, i), (5, i+6)), ((n-6, i), (n-6, i+6))):
                d.line([a, b], fill=(165, 168, 172))
        cells = np.asarray(Image.open(PARTS/f'tag36_11_{k:05d}.png').convert('L').resize((10, 10), Image.BOX)) > 128
        o = n/2-5*one
        for y, x in np.argwhere(~cells):
            d.rectangle([round(o+x*one), round(o+y*one), round(o+(x+1)*one)-1, round(o+(y+1)*one)-1], fill=(24, 24, 27))
        im.save(path)
    return path


def part(name, file, tags, turn, foot, cuts):
    """A part of the makers, turned by `turn` (3 x 3, applied to their coordinates) and lifted by `foot`. tags: (number, middle, side). cuts: (axis of the maker's frame, from, to, step): points along that way."""
    z = np.load(PARTS/f'{file}.npz')
    bm = bmesh.new()
    v = [bm.verts.new(p) for p in z['pos'].astype(float)]
    for t in z['tri']:
        bm.faces.new([v[i] for i in t])
    bmesh.ops.dissolve_limit(bm, angle_limit=.002, verts=bm.verts, edges=bm.edges)       # flat faces whole again, so that cuts leave no slivers
    for axis, a, b, step in cuts:
        n = np.eye(3)[axis]
        for x in np.linspace(a, b, round((b-a)/step)+1):
            bmesh.ops.bisect_plane(bm, geom=[*bm.verts, *bm.edges, *bm.faces], plane_co=n*x, plane_no=n, dist=2e-5)
    bmesh.ops.triangulate(bm, faces=bm.faces)
    ob = K._object(name, bm, K.material('furniture_print', WHITE, .55))
    K.box_uv(ob)
    uv = ob.data.uv_layers['UVMap'].data
    for k, middle, side in tags:
        R, slot = TURN[side], len(ob.data.materials)
        ob.data.materials.append(K.material(f'furniture_tag_{k:03d}', rough=.6, image=_tag(k)))
        found = 0
        for f in ob.data.polygons:
            p = R.T @ (np.array(f.center)-middle)
            if abs(p[2]) < .0004 and np.abs(p[:2]).max() < RECESS/2 and R[:, 2] @ np.array(f.normal) < -.99:
                f.material_index, found = slot, found+1
                for li in f.loop_indices:
                    q = R.T @ (np.array(ob.data.vertices[ob.data.loops[li].vertex_index].co)-middle)
                    uv[li].uv = .5+q[0]/RECESS, .5-q[1]/RECESS
        assert found, f'{name}: no recess for tag {k}'
    m = np.eye(4)
    m[:3, :3], m[2, 3] = turn, foot
    ob.data.transform(Matrix(m.tolist()))
    return ob


@K.model
def furniture_drawer_box():
    """The box for two drawers as it stands in the film: its open side to +y, the deep rim up. 112.5 x 97.5 mm, 121.5 mm high, walls 3.75 mm; two half-round rails of 3.75 mm radius on each inner wall, 45 mm apart."""
    tags = [(48, (0, 0, -.04775), 'back'), (49, (.05525, 0, 0), 'right'), (50, (-.05525, 0, 0), 'left'), (52, (0, -.066375, .04775), 'front')]
    return [part('box', 'drawer_box', tags, UPSIDE, .04125, [(2, -.0375, .0375, .0075)])]


@K.model
def furniture_drawer(tags=(53, 54, 55, 56, 57)):
    """A drawer, open above, knob to +y. 102.8 mm wide (front 110.3), 42.8 mm high, 82.5 mm long and the knob 17 mm; walls 3.75 to 4.5 mm, a half-round groove of 3.8 mm in both side walls. The two drawers of the set
    are the same but for the numbers on them; both get the mesh of the upper one."""
    where = ((0, 0, -.04025), 'back'), ((.050375, 0, 0), 'right'), ((-.050375, 0, 0), 'left'), ((-.0375, 0, .04025), 'front'), ((.0375, 0, .04025), 'front')
    return [part('drawer', 'drawer_container', [(k, *w) for k, w in zip(tags, where)], UPSIDE, .0255, [(2, -.0337, .0338, .0075), (1, -.0115, .0125, .006)])]


def _sheet(path):
    """The sheet with the four base tags (0 to 3), 48 mm each, 60 mm apart; seen from the arm's side they stand on their heads."""
    w, h = 390, 270                                      # 2 per mm: y 195 mm, x 135 mm
    im = Image.new('RGB', (w, h), (228, 230, 236))
    d = ImageDraw.Draw(im)
    for k, (x, y) in enumerate(((-60, -60), (60, -60), (-60, 60), (60, 60))):
        cells = np.asarray(Image.open(PARTS/f'tag36_11_{k:05d}.png').convert('L').resize((10, 10), Image.BOX)) > 128
        for j, i in np.argwhere(~cells):
            a, b = w/2-15+x+(i-5)*12, h/2+y+(j-5)*12
            d.rectangle([a, b, a+11, b+11], fill=(24, 24, 27))
    im.save(path)
    return path


@K.model
def black_bench():
    """The black bench top (the printed rails on it are wide_rail); the sheet with the base tags and the arm's foot plate lie on it. z = 0 is the top; x away from the arm, whose axis is x = y = 0."""
    black, leg = K.material('furniture_black', (.03, .032, .034), .62), K.material('furniture_leg', (.25, .26, .27), .5, .3)
    top = K.box('top', (-.12, -.45, -.03), (.95, .45, 0), black, .002, 2)
    sheet = K.box('sheet', (.213, -.1125, .0001), (.348, .0825, .0009), K.material('furniture_sheet_edge', (.88, .89, .91), .6))
    for f in sheet.data.polygons:
        if f.normal.z > .9:
            sheet.data.materials.append(K.material('furniture_sheet', rough=.6, image=_sheet(TEX/'furniture_sheet.png')))
            f.material_index = 1
    K.box_uv(sheet)
    uv = sheet.data.uv_layers['UVMap'].data
    for f in sheet.data.polygons:
        if f.material_index:
            for li in f.loop_indices:
                p = sheet.data.vertices[sheet.data.loops[li].vertex_index].co
                uv[li].uv = (p.y+.1125)/.195, 1-(p.x-.213)/.135      # the camera looks towards the arm: right in the picture is +y, down is +x
    foot = K.box('foot', (-.14, -.1, .0001), (.085, .1, .0143), K.material('furniture_steel', (.62, .63, .65), .35, .8), .003, 2)       # plate of 15 mm under the arm
    legs = [K.box(f'leg{i}', (x-.03, y-.03, -.74), (x+.03, y+.03, -.0301), leg, .002, 1) for i, (x, y) in enumerate(((-.06, -.39), (-.06, .39), (.89, -.39), (.89, .39)))]
    return [top, sheet, foot, *legs]


@K.model
def wide_rail(length=.35):
    """A printed rail, 21 mm wide and 30 mm high, along x, its origin in the middle of its foot."""
    n = max(1, round(length/.18))
    white = K.material('furniture_print', WHITE, .55)
    return [K.box(f'rail{i}', (-length/2+i*length/n+.0002, -.0105, .0001), (-length/2+(i+1)*length/n-.0002, .0105, .030), white, .0012, 2) for i in range(n)]


@K.model
def green_booth():
    """The green cloth behind the arm, and a plain room with three lamps in its ceiling (the room is a guess: the films do not show it). z = 0 is the bench's top."""
    green, grey, wall = K.material('furniture_green', (.02, .30, .13), .95), K.material('furniture_floor', (.36, .36, .37), .7), K.material('furniture_wall', (.70, .70, .69), .9)
    lamp = K.material('furniture_lamp', (1., .99, .97), .5, emit=14.)
    return [K.box('cloth', (-.62, -1.6, -.7395), (-.60, 1.6, 1.75), green), K.box('floor', (-1.4, -1.9, -.76), (2.4, 1.9, -.74), grey), K.box('ceiling', (-1.4, -1.9, 1.9), (2.4, 1.9, 1.92), wall),
            K.box('wall_a', (2.4005, -1.9, -.7395), (2.42, 1.9, 1.8995), wall), K.box('wall_b', (-1.42, -1.9, -.7395), (-1.4005, 1.9, 1.8995), wall),
            K.box('wall_c', (-1.4, -1.92, -.7395), (2.4, -1.9005, 1.8995), wall), K.box('wall_d', (-1.4, 1.9005, -.7395), (2.4, 1.92, 1.8995), wall),
            *[K.box(f'lamp{i}', (x-.15, y-.5, 1.87), (x+.15, y+.5, 1.8995), lamp) for i, (x, y) in enumerate(((.45, -1.), (.45, 1.), (1.5, 0)))]]


BACK = np.array([[0, 1., 0], [0, 0, -1.], [-1, 0, 0]])   # the cabinet on its back (+x): the way of the doors (+y) becomes +x
FACE = np.diag([1., -1, -1])                             # a door on its back: its handle (-z) up


def _door(name, file, tags, cuts=((1, -.0185, .0983, .0073),)):
    return [part(name, file, [(tags[0], (0, 0, 0), 'back'), (tags[1], (0, .07375, 0), 'back')], FACE, .01125, cuts)]


@K.model
def door_left():
    """The left door on its back, handle up; 48.8 x 123.8 mm, 12.5 thick, and an open sleeve along the side at -x: 10 mm inside, wall 1.25, a slit of 6 mm. It slides along -y of this model onto the rod."""
    return _door('door', 'cabinet_door_left', (139, 140))


@K.model
def door_right():
    """The right door: the mirror image, sleeve at +x."""
    return _door('door', 'cabinet_door_right', (141, 142))


@K.model
def cabinet_top():
    """The cabinet's top board, 120 x 57.5 x 30 mm, its smooth side up; under it the screw hole for the cabinet's neck."""
    from math import sqrt
    import models
    from models.threads import arc_ridge
    tags = [(129, (.00012, 0, -.0265), 'back'), (130, (.05888, 0, .001), 'right'), (131, (.00012, 0, .0285), 'front'), (132, (-.05862, 0, .001), 'left'), (133, (.00012, -.01375, .001), 'top')]
    if (PARTS / 'cabinet_top.npz').exists():
        board = part('board', 'cabinet_top', tags, UPSIDE, .015, [])
    else:
        board = K.load_part(models.path('cabinet_top'), 'board')
    # Drop the original CAD swept coil component (r < 17 mm, z in [3, 28] mm) and replace
    # with the exact FurnitureBench circular-arc thread (r_wall=12.5 mm, depth=1.5625 mm, arc=2.1875 mm).
    K.strip_components(board, lambda vs: max((v.co.x**2 + v.co.y**2)**.5 for v in vs) < .0175 and min(v.co.z for v in vs) > .003 and max(v.co.z for v in vs) < .028)
    mat = board.data.materials[0]
    p = .009375
    slope = .003125 / sqrt(.004375**2 - .003125**2)
    th = K.move(arc_ridge('thread', .0125, -.0015625, .0021875, p, 2., 0., .00625, mat,
                          fade=p / 12., slope=slope, face=0., foot=.0008), (.000125, .001, 0))
    return [board, th]
