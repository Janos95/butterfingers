"""PennPAL models: conference table, speckled lab table, plates, bowl, play balls, black duct tape roll, mug, Sharpie, Expo marker."""
from math import cos, pi, radians, sin

import numpy as np

from pathlib import Path
from models import kit as K, textures as T
model = K.model

TEX = Path(__file__).parent/'textures'


def _speckle(path):
    n = 1024
    r = np.random.default_rng(58)
    base = T._mix([.46, .50, .48], [.54, .58, .56], T._noise(n, n, (12, 12), 59))
    light = r.random((n, n)) > .965
    dark = r.random((n, n)) > .975
    im = np.where(light[..., None], [.68, .71, .69], base)
    im = np.where(dark[..., None], [.30, .33, .32], im)
    return T._save(path, im)


def _zrings(pts, step=.0045):
    """Subdivide profile segments so adjacent vertices are at most ~step apart."""
    out = [pts[0]]
    for a, b in zip(pts, pts[1:]):
        d = float(np.hypot(b[0]-a[0], b[1]-a[1]))
        n = max(1, int(np.ceil(d/step)))
        for k in range(1, n+1):
            t = k/n
            out.append((a[0]+(b[0]-a[0])*t, a[1]+(b[1]-a[1])*t))
    return out


@model
def grey_conf_table(props='marker', ground=-.75, h=1.95):
    """Grey laminate conference table (top at z=0) in the PennPAL office room, with blue chairs, far cabinets and background clutter."""
    top = K.material('conference_table_grey', (.58, .58, .57), .38)
    dark = K.material('conference_carpet', (.11, .11, .12), .9)
    leg = K.material('conference_leg', (.35, .35, .36), .4, .6)
    a = radians(-10.)
    at = lambda u, v: (.244+u*cos(a)-v*sin(a), -.816+u*sin(a)+v*cos(a))
    parts = [K.extrude('table', [at(0, 0), at(.80, 0), at(.80, 1.57), at(0, 1.57)], -.028, 0, top, .002, 2)]
    parts += [K.extrude(f'leg_{i}', [at(u-.025, v-.025), at(u+.025, v-.025), at(u+.025, v+.025), at(u-.025, v+.025)], ground+.0002, -.0282, leg)
              for i, (u, v) in enumerate(((.08, .08), (.72, .08), (.72, 1.49), (.08, 1.49)))]
    # Clear water bottle on far right of table (well away from workspace)
    bottle_mat = K.material('conference_bottle', (.76, .80, .83), .12)
    label_mat = K.material('conference_bottle_lbl', (.74, .32, .14), .4)
    cap_mat = K.material('conference_bottle_cap', (.88, .88, .88), .35)
    btl = K.revolve('water_bottle', [(0, .0002), (.030, .0002), (.032, .008), (.032, .135), (.014, .175), (.014, .195), (0, .195)], bottle_mat, 24)
    K.paint(btl, label_mat, lambda q, n: .055 < q.z < .105)
    K.paint(btl, cap_mat, lambda q, n: q.z > .178)
    parts.append(K.move(btl, (.855, -.255, 0)))
    # Static far-left clutter (bamboo mug stand + tray/markers), kept clear of active workspace (y > +0.34)
    wood = K.material('conference_stand_wood', (.68, .50, .28), .45)
    blue_base = K.material('conference_stand_blue', (.28, .58, .74), .4)
    stand_base = K.revolve('mug_stand', [(0, .0002), (.075, .0002), (.075, .010), (.012, .012), (.011, .28), (0, .28)], blue_base, 24)
    parts.append(K.move(stand_base, (.745, .445, 0)))
    if props == 'marker':
        beige = K.material('conference_tray_beige', (.76, .71, .58), .45)
        black = K.material('conference_fork_blk', (.04, .04, .045), .35)
        ring = lambda d, z, r=.018: [(x, y, z) for x, y in K.rounded_rect((-.062+d, -.100+d), (.062-d, .100-d), r-.4*d, 5)]
        tray = K.loft('fork_tray', [ring(.010, .0002), ring(.002, .032), ring(0, .036), ring(.005, .036), ring(.012, .003)], beige)
        parts.append(K.move(tray, (.595, .395, 0), (0, 0, 12)))
        for i, (dx, dy) in enumerate(((-.018, -.01), (.0, .005), (.018, -.005))):
            parts.append(K.move(K.box(f'fork_{i}', (-.006, -.068, 0), (.006, .068, .006), black, .001, 1), (.595+dx, .395+dy, .008+.007*i), (0, 0, 15+6*i)))
    else:
        parts.append(K.move(K.box('white_box', (-.050, -.040, .0002), (.050, .040, .055), K.material('conference_wbox', (.84, .84, .82), .55), .001, 1), (.81, .41, 0), (0, 0, 22)))
        for i, (mx, my, yaw, rgb) in enumerate(((.66, .40, 82, (.06, .42, .12)), (.72, .45, 65, (.72, .08, .06)))):
            m = K.revolve(f'bg_marker_{i}', [(0, -.062), (.009, -.062), (.009, .062), (0, .062)], K.material(f'conference_bgm_{i}', (.86, .86, .85), .35), 16)
            K.paint(m, K.material(f'conference_bgc_{i}', rgb, .35), lambda q, n: q.z > .02)
            parts.append(K.move(m, (mx, my, .0092), (0, 90, yaw)))
    # Room shell, cupboards, blue chairs, lamps
    wall = K.material('conference_wall', (.48, .48, .47), .9)
    cup = K.material('conference_cupboard', (.68, .68, .66), .6)
    x0, x1, y0, y1 = -2.0, 2.0, -2.9, 2.6
    parts += [
        K.box('floor', (x0-.1, y0-.1, ground-.08), (x1+.1, y1+.1, ground), dark),
        K.box('wall_l', (x0, y1, ground), (x1, y1+.1, h), wall),
        K.box('wall_r', (x0, y0-.1, ground), (x1, y0, h), K.material('conference_wall_dark', (.14, .14, .15), .85)),
        K.box('wall_front', (x0-.1, y0-.1, ground), (x0-.0003, y1+.1, h), wall),
        K.box('wall_rear', (x1+.0003, y0-.1, ground), (x1+.1, y1+.1, h), wall),
        K.box('ceiling', (x0-.1, y0-.1, h+.0003), (x1+.1, y1+.1, h+.08), K.material('conference_ceiling', (.86, .86, .85), .9)),
    ]
    parts += [K.box(f'cupboard_{i}', (1.55, -1.9+.62*i, ground+.0003), (x1-.0003, -1.905+.62*(i+1), 1.35), cup, .003, 1) for i in range(5)]
    blue = K.material('conference_chair_blue', (.12, .26, .52), .85)
    parts += [K.box('chair_a', (1.17, -.62, -.15), (1.22, -.22, .18), blue, .02, 3), K.box('chair_b', (1.25, .28, -.15), (1.30, .68, .18), blue, .02, 3)]
    lamp = K.material('conference_lamp', (1., .99, .97), .5, emit=15.)
    return parts+[K.box(f'lamp_{i}', p, q, lamp) for i, (p, q) in enumerate((((.1, -.6, h-.04), (.7, 0, h-.0005)), ((.1, .7, h-.04), (.7, 1.3, h-.0005)), ((-1.3, -.2, h-.04), (-.7, .4, h-.0005))))]


@model
def paper_plate(r=.118, h=.0185):
    """White disposable paper plate with a flat center and sloped rim, bottom at z=0."""
    white = K.material('conference_paper_white', (.90, .90, .88), .55)
    prof = [(0, 0), (.068, 0), (.082, .002), (r-.008, h-.003), (r, h-.0015), (r-.0015, h),
            (r-.010, h-.0015), (.080, .0055), (.066, .0045), (0, .0045)]
    return [K.revolve('paper_plate', prof, white, 48)]


@model
def conference_white_bowl(r=.094, h=.078):
    """Glossy white porcelain bowl, bottom at z=0, inner floor at z=0.0095."""
    white = K.material('conference_bowl_white', (.91, .90, .87), .22)
    prof = [(0, 0), (.042, 0), (.075, .035), (r, h-.001), (r-.0015, h), (r-.0035, h-.001),
            (.071, .036), (.040, .0095), (0, .0095)]
    return [K.revolve('conference_white_bowl', prof, white, 48)]


@model
def play_ball(r=.0190, rgb=(.90, .22, .05), tag='orange'):
    """Smooth plastic play ball (38 mm diameter), centered at origin, ~4.2 mm mesh spacing."""
    mat = K.material('conference_ball_'+tag, rgb, .32)
    prof = [(r*sin(pi*k/14), -r*cos(pi*k/14)) for k in range(15)]
    return [K.revolve('play_ball', prof, mat, 24)]


@model
def round_expo_marker(r=.0118, length=.126, rgb=(.06, .14, .74), tag='blue'):
    """Thick round whiteboard marker lying along x, cap towards +x, origin at middle, ~4.5 mm rings."""
    barrel = K.material('conference_expo_barrel', (.88, .88, .86), .30)
    cap = K.material('conference_expo_'+tag, rgb, .32)
    grey = K.material('conference_expo_print', (.42, .44, .48), .4)
    a, b = -length/2, length/2
    c = b-.042
    raw = [(0, a), (r*.68, a), (r*.86, a+.002), (r*.95, a+.006), (r*.98, a+.014), (r*.98, c-.001),
           (r, c), (r, b-.005), (r*.88, b-.0015), (r*.62, b), (0, b)]
    ob = K.revolve('round_expo_marker', _zrings(raw, .0045), barrel, 28)
    K.paint(ob, cap, lambda q, n: q.z > c-.0005)
    K.paint(ob, grey, lambda q, n: a+.032 < q.z < c-.012 and abs(q.x) < r*.45 and q.y > 0)
    return [K.move(ob, rot=(0, 90, 0))]


@model
def speckled_table(props='tape', ground=-.75, h=2.0):
    """Speckled grey-green laminate PennPAL lab table (top at z=0), walls, metal conduit pipe and background clutter."""
    top = K.material('conference_speckle', rough=.42, image=_speckle(TEX/'conference_speckle.jpg'))
    leg = K.material('conference_tbl_leg', (.18, .18, .19), .45, .5)
    # Table oriented with slight yaw matching PennPAL 06b0ffa5 room
    a = radians(5.)
    at = lambda u, v: (.26+u*cos(a)-v*sin(a), -.76+u*sin(a)+v*cos(a))
    tbl = K.extrude('table', [at(0, 0), at(.70, 0), at(.70, 1.56), at(0, 1.56)], -.032, 0, top, .003, 2)
    parts = [K.box_uv(tbl, .55)]
    parts += [K.extrude(f'leg_{i}', [at(u-.025, v-.025), at(u+.025, v-.025), at(u+.025, v+.025), at(u-.025, v+.025)], ground+.0002, -.0322, leg)
              for i, (u, v) in enumerate(((.08, .08), (.62, .08), (.62, 1.48), (.08, 1.48)))]
    blk = K.material('conference_zed_box', (.06, .06, .065), .45)
    wht = K.material('conference_small_wht', (.86, .86, .84), .5)
    org = K.material('conference_small_org', (.84, .38, .08), .5)
    red = K.material('conference_scis_red', (.76, .10, .12), .35)
    if props == 'tape':
        # Black ZED2 box on left (+y), white/orange boxes on far side (+x)
        parts.append(K.move(K.box('zed_box', (-.052, -.112, .0002), (.052, .112, .072), blk, .002, 1), (.455, .240, 0), (0, 0, -40)))
        parts.append(K.move(K.box('small_box_1', (-.045, -.052, .0002), (.045, .052, .095), wht, .001, 1), (.720, .035, 0), (0, 0, 8)))
        b2 = K.box('small_box_2', (-.055, -.075, .0002), (.055, .075, .036), wht, .001, 1)
        K.paint(b2, org, lambda q, n: q.x < -.048)
        parts.append(K.move(b2, (.705, -.125, 0), (0, 0, 12)))
    elif props == 'cup':
        # Two black ZED2 boxes + red scissors on box1 + flat Wrap-It box on right
        parts.append(K.move(K.box('zed_box_1', (-.052, -.112, .0002), (.052, .112, .072), blk, .002, 1), (.575, .320, 0), (0, 0, 22)))
        parts.append(K.move(K.box('scis_prop', (-.025, -.065, .0722), (.025, .065, .080), red, .002, 1), (.575, .320, 0), (0, 0, 52)))
        parts.append(K.move(K.box('zed_box_2', (-.052, -.112, .0002), (.052, .112, .072), blk, .002, 1), (.725, -.055, 0), (0, 0, -78)))
        parts.append(K.move(K.box('wrapit_box', (-.065, -.135, .0002), (.065, .135, .048), blk, .002, 1), (.655, -.345, 0), (0, 0, -82)))
    # Room shell: light grey-white wall, horizontal metal pipe, blue trash bin, overhead lamps
    wall = K.material('conference_lab_wall', (.74, .75, .74), .88)
    floor = K.material('conference_lab_floor', (.28, .29, .30), .85)
    pipe = K.material('conference_pipe', (.46, .48, .48), .35, .75)
    x0, x1, y0, y1 = -1.6, 1.8, -2.0, 2.0
    parts += [
        K.box('floor', (x0-.1, y0-.1, ground-.08), (x1+.1, y1+.1, ground), floor),
        K.box('wall_l', (x0, y1, ground), (x1, y1+.1, h), wall),
        K.box('wall_r', (x0, y0-.1, ground), (x1, y0, h), wall),
        K.box('wall_front', (x0-.1, y0-.1, ground), (x0-.0003, y1+.1, h), wall),
        K.box('wall_rear', (x1+.0003, y0-.1, ground), (x1+.1, y1+.1, h), wall),
        K.box('ceiling', (x0-.1, y0-.1, h+.0003), (x1+.1, y1+.1, h+.08), K.material('conference_lab_ceil', (.88, .88, .87), .9)),
        K.move(K.revolve('conduit_pipe', [(0, -1.9), (.024, -1.9), (.024, 1.9), (0, 1.9)], pipe, 16), (1.35, 0, .28), (90, 0, 0)),
        K.box('blue_bin', (1.42, -1.55, ground+.0003), (1.75, -1.15, -.14), K.material('conference_bin_blue', (.10, .28, .66), .55), .01, 2),
    ]
    lamp = K.material('conference_lab_lamp', (1., .99, .97), .5, emit=16.)
    return parts+[K.box(f'lamp_{i}', p, q, lamp) for i, (p, q) in enumerate((((.1, -.5, h-.04), (.7, .2, h-.0005)), ((-.9, -.3, h-.04), (-.3, .4, h-.0005))))]


@model
def ceramic_plate(r=.125, h=.022):
    """Cream-ivory glazed ceramic plate with raised rim, bottom at z=0, inner floor at z=0.006."""
    glaze = K.material('conference_cream_plate', (.86, .84, .76), .18)
    prof = [(0, 0), (.088, 0), (.106, .004), (r-.004, h-.004), (r, h-.001), (r-.003, h),
            (r-.006, h-.002), (.102, .009), (.085, .006), (0, .006)]
    return [K.revolve('ceramic_plate', prof, glaze, 48)]


@model
def black_tape_roll(r=.0585, core=.0355, height=.050):
    """Black 2-inch duct tape roll lying flat (bottom at z=0), wall 23 mm thick, ~4.8 mm rings on inner & outer walls."""
    outer = K.material('conference_tape_blk', (.055, .055, .060), .42)
    edge = K.material('conference_tape_edge', (.36, .38, .40), .65)
    paper = K.material('conference_tape_core', (.84, .84, .82), .75)
    # Closed toroidal profile (revolved without pole vertices)
    raw = [(core, 0), (r, 0), (r, height), (core, height), (core, 0)]
    pts = _zrings(raw, .0048)[:-1]
    # Build watertight revolved tube directly with K.revolve-style ring loft
    n = 56
    rings = []
    for rad, z in pts:
        rings.append([(rad*cos(2*pi*k/n), rad*sin(2*pi*k/n), z) for k in range(n)])
    # Use K.revolve via a closed profile? K.revolve connects first & last only if open; let's use closed ring loft!
    import bmesh, bpy
    bm = bmesh.new()
    verts = [[bm.verts.new(p) for p in ring] for ring in rings]
    m = len(rings)
    for i in range(m):
        r0, r1 = verts[i], verts[(i+1)%m]
        for k in range(n):
            bm.faces.new((r0[k], r0[(k+1)%n], r1[(k+1)%n], r1[k]))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    me = bpy.data.meshes.new('black_tape_roll')
    bm.to_mesh(me); bm.free()
    ob = bpy.data.objects.new('black_tape_roll', me)
    bpy.context.collection.objects.link(ob)
    ob.data.materials.append(outer)
    K.paint(ob, paper, lambda q, norm: np.hypot(q.x, q.y) < core+.0012 and .001 < q.z < height-.001)
    K.paint(ob, edge, lambda q, norm: q.z < .0008 or q.z > height-.0008)
    return [ob]


@model
def black_red_cup(r_bot=.034, r_top=.043, height=.090):
    """Matte black ceramic mug with bright red interior and side handle, bottom at z=0."""
    blk = K.material('conference_mug_blk', (.05, .05, .055), .35)
    red = K.material('conference_mug_red', (.78, .12, .04), .18)
    raw = [(0, 0), (r_bot, 0), (r_top, height-.002), (r_top-.002, height), (r_top-.0045, height-.002),
           (r_bot-.005, .008), (0, .008)]
    body = K.revolve('black_red_cup', _zrings(raw, .005), blk, 40)
    K.paint(body, red, lambda q, norm: q.z > .006 and np.hypot(q.x, q.y) < (r_bot+(r_top-r_bot)*q.z/height)-.0018)
    # C-handle along +x
    path = [(r_bot+.002, 0, .022), (r_top+.020, 0, .025), (r_top+.025, 0, .048), (r_top+.020, 0, .070), (r_top-.002, 0, .074)]
    handle = K.sweep('handle', K.smooth(path, 3), [(0.005*cos(2*pi*k/12), 0.007*sin(2*pi*k/12)) for k in range(12)], blk)
    K.join(body, handle)
    return [body]


@model
def conference_sharpie(r_cap=.0064, r_bar=.0055, length=.138, rgb=(.06, .16, .76), tag='blue'):
    """Sharpie permanent marker standing along z (cap at +z, origin at middle), ~4.5 mm rings."""
    wht = K.material('conference_sharpie_wht', (.88, .88, .86), .28)
    cap = K.material('conference_sharpie_'+tag, rgb, .28)
    grey = K.material('conference_sharpie_txt', (.12, .12, .14), .4)
    a, b = -length/2, length/2
    c = b-.046
    raw = [(0, a), (r_bar*.65, a), (r_bar*.90, a+.003), (r_bar, a+.010), (r_bar, c-.001),
           (r_cap, c), (r_cap, b-.018), (r_cap*.82, b-.005), (r_cap*.50, b), (0, b)]
    ob = K.revolve('conference_sharpie', _zrings(raw, .0045), wht, 24)
    K.paint(ob, cap, lambda q, n: q.z > c-.0005)
    K.paint(ob, grey, lambda q, n: a+.030 < q.z < c-.012 and abs(q.x) < r_bar*.4 and q.y > 0)
    return [ob]
