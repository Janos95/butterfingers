"""The lab corner of the DROID recordings AUTOLab+84bd5053+2023-10-13 (20h and 21h): a narrow white unit of three open compartments on a black cabinet, and what lies in it.

Unit and cube: one fit of 22 corners in the pictures of both room cameras and 32 in four pictures of the wrist camera, 3 px in the middle (the cube is a 57 mm one and gives the scale)."""
import numpy as np

from models import kit as K
from models.room import ceiling

CELL = dict(b=(22, 48, 128), B=(20, 60, 150), w=(224, 226, 222), g=(98, 172, 84), t=(0, 118, 100), o=(226, 108, 34), r=(206, 52, 40), y=(236, 208, 60))
# seen from outside, top row first; the back and the bottom are never seen clearly
FACES = dict(front='btw bBb wbb', top='goo roo owr', left='bww www boo', right='tgg ggg ggg', back='yyw yyr oyy', bottom='rry yrr gry')


def _face(name):
    """One side of the cube: nine rounded stickers on black."""
    from PIL import Image, ImageDraw
    f = K.TEX/f'puzzle_cube_{name}.png'
    if not f.exists():
        im = Image.new('RGB', (384, 384), (14, 14, 15))
        d = ImageDraw.Draw(im)
        for j, row in enumerate(FACES[name].split()):
            for i, c in enumerate(row):
                d.rounded_rectangle([128*i+8, 128*j+8, 128*i+119, 128*j+119], 12, fill=CELL[c])
        im.save(f)
    return f


@K.model
def puzzle_cube(a=.057):
    """3 x 3 puzzle cube, not solved. z = 0 is what it stands on, -x the side with the most blue."""
    h, e = a/2, .0009
    black = K.material('cube_black', (.016, .016, .018), .35)
    body = K.box('cube', (-h+e/2, -h+e/2, e/2), (h-e/2, h-e/2, a-e/2), black, .0010, 2)
    out = [body]
    for name, k, sign, axes in (('front', 0, -1, (1, 2)), ('back', 0, 1, (1, 2)), ('left', 1, 1, (0, 2)),
                                ('right', 1, -1, (0, 2)), ('top', 2, 1, (1, 0)), ('bottom', 2, -1, (1, 0))):
        lo, hi = np.array([-h+.0010]*3), np.array([h-.0010]*3)
        lo[k], hi[k] = (h-e, h) if sign > 0 else (-h, -h+e)
        c = K.box(name, lo+[0, 0, h], hi+[0, 0, h], K.material(f'cube_{name}', rough=.3, image=_face(name)), .0002, 1)
        A, B = np.array([-h, -h, 0]), np.array([h, h, a])
        # u runs to the right for somebody who looks at that side: from the front +y is on the left
        K.fit_uv(c, A[list(axes)], B[list(axes)], axes, flip=name in ('front', 'left', 'top', 'bottom'))
        K.join(body, c)
    K.bisect(body, (-h, -h, 0), (h, h, a), .0045)          # contacts are looked for at mesh points only: without these the pads sink into the faces unnoticed
    return [body]


def _chips(path):
    """Raw edge of a chipboard."""
    from PIL import Image, ImageFilter
    f = K.TEX/path
    if not f.exists():
        r = np.random.default_rng(5)
        n = np.array(Image.fromarray((r.random((128, 512))*255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(1.6)), float)
        n = np.clip((n-n.mean())/n.std()*.5, -1.4, 1.4)[..., None]
        Image.fromarray(np.clip(np.array([150, 112, 66])+n*np.array([44, 40, 32]), 0, 255).astype(np.uint8)).save(f, quality=92)
    return f


@K.model
def white_cubby(w=.315, depth=.290, height=.882, t=.0140, shelves=(.298, .603)):
    """Narrow white unit of three compartments, open in front and behind, raw chipboard edges in front. The origin is the front left upper corner (front: -x, left: +y); it stands `height` lower."""
    white = K.material('cubby_white', (.84, .84, .82), .45)
    chip = K.material('cubby_edge', rough=.85, image=_chips('cubby_chips.jpg'))
    e, parts = .0008, []

    def board(name, Y, Z):
        """Y to the right, Z up; the front millimetre is the raw edge."""
        parts.append(K.box(name, (e, -Y[1], Z[0]), (depth, -Y[0], Z[1]), white, .0006, 1))
        s = K.box(name+'_edge', (0, -Y[1], Z[0]), (e, -Y[0], Z[1]), chip, 0)
        K.fit_uv(s, (0, 0), (.35, .0875), (1, 2) if Y[1]-Y[0] > .1 else (2, 1))
        parts.append(s)
    board('side_left', (0, t), (-height, 0))
    board('side_right', (w-t, w), (-height, 0))
    for i, z in enumerate((0, -shelves[0], -shelves[1], -height+t)):
        board(f'board_{i}', (t+.0001, w-t-.0001), (z-t, z))
    return parts


@K.model
def cubby_boxes():
    """What lies in the two lower compartments of white_cubby, in its frame: a flat white box with a dark violet one on it, a small black box."""
    violet, white = K.material('box_violet', (.055, .045, .16), .35), K.material('box_white', (.82, .82, .81), .5)
    black = K.material('box_black', (.018, .018, .02), .4)
    a = K.box('white_box', (.045, -.235, -.6028), (.235, -.050, -.5430), white, .001, 1)
    b = K.box('violet_box', (.050, -.225, -.5428), (.230, -.050, -.4150), violet, .001, 1)
    K.join(b, K.box('violet_print', (.0496, -.190, -.500), (.0504, -.090, -.450), K.material('box_violet_dark', (.02, .018, .05), .4), 0))
    c = K.move(K.box('black_box', (-.045, -.055, .0002), (.045, .055, .075), black, .002, 1), rot=(0, 0, 25))
    return [a, b, K.move(c, (.150, -.120, -.868))]


@K.model
def cubby_board_room(ground=-.80, h=1.75, x=1.65, y=1.0):
    """Corner of the lab in the arm's frame: a whiteboard wall opposite the arm, a grey door and a striped curtain on its left, desks with screens on the right; the black cabinet under the unit. The arm's base is the origin."""
    X0, Y0 = -1.9, -2.4
    carpet, wall = K.material('carpet_dark', (.10, .105, .11), .95), K.material('lab_wall', (.70, .70, .69), .9)
    grey = K.material('lab_wainscot', (.36, .37, .38), .8)
    board, door = K.material('whiteboard', (.82, .83, .83), .25), K.material('lab_door', (.62, .62, .60), .6)
    dark = K.material('lab_black', (.025, .025, .028), .5)
    parts = [K.box('floor', (X0-.1, Y0-.1, ground-.1), (x+.1, y+.1, ground), carpet),
             K.box('wall_right', (X0, Y0-.1, ground), (x+.1, Y0, h), wall),
             K.box('wall_near', (X0-.1, Y0-.1, ground), (X0-.0002, y+.1, h), wall),
             K.box('wall_far', (x, Y0+.0002, ground), (x+.1, y+.1, h), wall),
             K.box('wall_left', (X0, y, ground), (x-.0002, y+.1, h), wall), ceiling(X0, x, Y0, y, h),
             K.box('whiteboard', (x-.012, Y0+.02, -.02), (x-.0002, y-.02, h-.10), board, .001, 1),
             K.box('wainscot', (x-.008, Y0+.02, ground+.0002), (x-.0002, y-.02, -.022), grey)]
    parts += [K.box('door', (.66, y-.020, ground+.0002), (1.52, y-.0002, 1.30), door, .002, 1),
              K.box('door_left', (.58, y-.032, ground+.0002), (.655, y-.0002, 1.36), grey, .002, 1),
              K.box('door_right', (1.525, y-.032, ground+.0002), (1.585, y-.0002, 1.36), grey, .002, 1),
              K.box('door_handle', (1.10, y-.062, .02), (1.22, y-.046, .042), K.material('lab_steel', (.55, .55, .56), .3, metal=.8), .004, 1),
              K.box('door_neck', (1.185, y-.047, .021), (1.205, y-.0195, .041), K.material('lab_steel', (.55, .55, .56), .3, metal=.8))]
    tones = [K.material('curtain_orange', (.80, .27, .09), .9), K.material('curtain_cream', (.80, .74, .52), .9),
             K.material('curtain_blue', (.12, .36, .50), .9), K.material('curtain_green', (.42, .60, .40), .9)]
    for i in range(20):
        parts.append(K.box(f'curtain_{i}', (-.62+.056*i, y-.042-.008*(i % 2), ground+.05), (-.565+.056*i, y-.034, h-.25), tones[i % 4]))
    frame = K.box('picture', (x-.030, .445-.31, -.010), (x-.0122, .465, .325), dark, .001, 1)
    K.join(frame, K.box('picture_sheet', (x-.0305, .445-.285, .018), (x-.0295, .440, .300), K.material('sheet', (.80, .81, .80), .6)))
    parts += [frame, K.box('picture_grey', (x-.031, .235, .09), (x-.0306, .365, .235), K.material('sheet_grey', (.33, .35, .35), .7))]
    parts.append(K.box('cabinet', (.500, -.375, ground+.0002), (1.02, .135, -.4172), dark, .004, 2))
    wood = K.material('desk_wood', (.40, .25, .14), .5)
    parts += [K.box('desk', (.98+.12, -2.0, -.130), (x-.02, .20, -.100), wood, .003, 1),
              K.box('desk_foot_0', (1.20, .10, ground+.0002), (1.55, .16, -.1302), dark),
              K.box('desk_foot_1', (1.20, -1.95, ground+.0002), (1.55, -1.89, -.1302), dark)]
    for i, v in enumerate((-.62, -1.22, -1.75)):
        parts += [K.box(f'screen_{i}', (1.44, v-.25, .02), (1.47, v+.25, .34), dark, .004, 1),
                  K.box(f'screen_foot_{i}', (1.40, v-.09, -.0998), (1.51, v+.09, -.088), dark),
                  K.box(f'screen_neck_{i}', (1.446, v-.02, -.0878), (1.464, v+.02, .0198), dark)]
    seat = K.material('chair_grey', (.16, .165, .175), .8)
    parts += [K.box('chair_seat', (.75, -.98, -.36), (1.20, -.52, -.29), seat, .02, 2),
              K.box('chair_back', (.70, -.96, -.26), (.75, -.54, .22), seat, .015, 2),
              K.box('chair_arm', (.752, -.78, -.42), (.80, -.72, -.10), dark, .003, 1),
              K.box('chair_post', (.95, -.78, ground+.06), (1.0, -.72, -.3602), dark),
              K.box('chair_foot', (.72, -1.0, ground+.0002), (1.24, -.5, ground+.058), dark, .01, 1)]
    parts += [K.box('case', (1.15, .50, ground+.0002), (1.58, .95, -.38), dark, .02, 2),
              K.box('purifier', (.80, .50, ground+.0002), (1.02, .92, -.45), K.material('purifier_white', (.80, .80, .79), .4), .03, 3)]
    lamp = K.material('lab_lamp_2', (1., .99, .97), .5, emit=15.)
    for i, (a, b) in enumerate(((.1, .4), (.1, -1.1), (1.0, -.4))):
        parts.append(K.box(f'lamp_{i}', (a-.3, b-.3, h-.04), (a+.3, b+.3, h-.0005), lamp))
    return K.cut_up(parts)
