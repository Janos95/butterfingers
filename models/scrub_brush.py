"""Kitchen (DROID TRI+52ca9b6a 2024-01-03): small black table beside pale green stove, zebra-striped wooden bowl, white-and-green scrub brush."""
from math import cos, pi, sin

import bmesh
import numpy as np

from models import kit as K, textures as T
from models.kitchen_robot_stand import slab
from models.lab_tableware import cut_up
from models.kit import TEX, model


def _zebra_wood(path):
    """Warm natural wood with dark espresso vertical zebra stripes on the outside of the bowl."""
    n = 512
    y, x = np.mgrid[0:n, 0:n]
    wave = np.sin(x * 2*pi / 42.0 + 0.8*np.sin(y * 2*pi / 160.0))
    stripe = (wave > 0.25).astype(float)
    grain = T._noise(n, n, (80, 12), 51)
    tan = np.array([.58, .42, .20]) * (.90 + .20*grain[..., None])
    dark = np.array([.07, .05, .04]) * (.90 + .20*grain[..., None])
    return T._save(path, np.clip(tan*(1-stripe[..., None]) + dark*stripe[..., None], 0, 1))


@model
def white_scrub_brush(length=.128, width=.048, height=.072, handle_w=.021):
    """White-and-green plastic kitchen scrub brush with arched top handle (~21 mm wide, dense 4-5 mm mesh).
    Origin at center of bottom of bristles (z=0), length along x."""
    white = K.material('dining_bins_brush_white', (.88, .89, .87), .35)
    green = K.material('dining_bins_brush_green', (.28, .54, .22), .75)
    grip_m = K.material('dining_bins_brush_grip', (.12, .13, .14), .60)
    hx, hy = length/2, width/2
    # Stiff bristle block (z=0..0.022) + rigid white base plate (z=0.0215..0.036)
    bristles = K.extrude('bristles', K.rounded_rect((-hx*.92, -hy*.88), (hx*.92, hy*.88), .012, 5), 0., .022, green, .001, 1)
    base = K.extrude('base', K.rounded_rect((-hx, -hy), (hx, hy), .016, 6), .0215, .036, white, .002, 2)
    # Front and rear handle pillars + top arched handle bar (~21 mm wide, subdivided every 4-5 mm!)
    hw = handle_w/2
    p_front = K.box('pf', (hx-.028, -hw, .034), (hx-.008, hw, .068), white, .002, 1)
    p_rear = K.box('pr', (-hx+.008, -hw, .034), (-hx+.026, hw, .062), white, .002, 1)
    hbar = K.box('hbar', (-hx+.010, -hw, .054), (hx-.010, hw, height), grip_m, .0025, 2)
    # Subdivide handle bar & bristles/base so vertices are every ~4-5 mm where jaws touch!
    for part in (hbar, bristles, base):
        bm = bmesh.new()
        bm.from_mesh(part.data)
        bmesh.ops.subdivide_edges(bm, edges=bm.edges[:], cuts=4, use_grid_fill=True)
        bm.to_mesh(part.data); bm.free()
    return [bristles, base, p_front, p_rear, hbar]


@model
def zebra_bowl(r_top=.132, r_bot=.068, height=.124, wall=.010, cloth_z=.036):
    """Large round zebra-striped wooden salad bowl with a folded green/white cloth cushion inside bottom. Origin at center of bottom (z=0)."""
    wood_in = K.material('dining_bins_bowl_in', (.56, .40, .18), .45)
    zebra = K.material('dining_bins_bowl_out', rough=.42, image=_zebra_wood(TEX/'dining_bins_bowl_out.jpg'))
    cloth = K.material('dining_bins_bowl_cloth', (.68, .72, .66), .88)
    prof = [
        (0., 0.), (r_bot, 0.), (r_bot+.022, .022), (r_bot+.046, .060), (r_top-.004, height-.012),
        (r_top, height-.003), (r_top-.004, height), (r_top-wall, height), (r_top-wall-.004, height-.010),
        (r_bot+.034, .060), (r_bot+.010, .026), (0., .014),
    ]
    bowl = K.revolve('bowl', prof, wood_in, 64)
    K.paint(bowl, zebra, lambda c, n: n.x*c.x + n.y*c.y > 0 and c.z > .005)
    # Folded cloth pad resting inside bottom of bowl (flat top at cloth_z)
    pad = K.revolve('cloth_pad', [(0., .0145), (r_bot+.012, .0145), (r_bot+.020, cloth_z-.004), (r_bot+.012, cloth_z), (0., cloth_z)], cloth, 32)
    return [bowl, pad]


@model
def kit_table(x0=.26, x1=.86, y0=-.68, y1=.28, top_t=.032, ground=-.70):
    """Small matte-black wooden kitchen side table with grey woven placemat and static props. Origin at z=0 = tabletop surface."""
    black = K.material('dining_bins_kit_black', (.032, .032, .034), .48)
    mat_m = K.material('dining_bins_kit_mat', (.34, .36, .37), .85)
    cork = K.material('dining_bins_kit_cork', (.44, .34, .20), .82)
    parts = [
        slab('top', (x0, y0, -top_t), (x1, y1, 0.), black, .35, .002, 1),
        K.box('leg_0', (x0+.03, y0+.03, ground), (x0+.08, y0+.08, -top_t-.0002), black),
        K.box('leg_1', (x1-.08, y0+.03, ground), (x1-.03, y0+.08, -top_t-.0002), black),
        K.box('leg_2', (x0+.03, y1-.08, ground), (x0+.08, y1-.03, -top_t-.0002), black),
        K.box('leg_3', (x1-.08, y1-.08, ground), (x1-.03, y1-.03, -top_t-.0002), black),
    ]
    cut_up(parts)
    parts += [
        # Thin grey placemat on +y side of table (well clear of sweeping area)
        K.box('placemat', (.30, -.02, .0015), (.74, .25, .0045), mat_m),
        # Round cork trivet beside the wooden bowl
        K.move(K.revolve('trivet', [(0., .0015), (.085, .0015), (.085, .009), (0., .009)], cork, 36), (.46, -.34, 0.)),
    ]
    return parts


@model
def scrub_kitchen(ground=-.75):
    """Kitchen corner of TRI 2024-01-03: cream walls, white panelled door, vintage pale-green gas stove beside the table, tile floor, overhead lights."""
    wall = K.material('dining_bins_kit_wall', (.74, .73, .67), .82)
    ceil = K.material('dining_bins_kit_ceil', (.82, .82, .80), .85)
    floor = K.material('dining_bins_kit_floor', (.48, .44, .38), .55)
    stove = K.material('dining_bins_stove', (.72, .78, .72), .32)
    grate = K.material('dining_bins_grate', (.08, .09, .09), .55)
    door = K.material('dining_bins_door', (.86, .87, .86), .45)
    lamp = K.material('dining_bins_kit_lamp', (1.0, .96, .88), .4, emit=24.)
    parts = [
        slab('floor', (-1.4, -1.8, ground-.05), (2.2, 1.8, ground), floor, .7),
        slab('ceiling', (-1.4, -1.8, 2.05), (2.2, 1.8, 2.12), ceil, .8),
        slab('wall_far', (1.05, -1.8, ground), (1.15, 1.8, 2.1), wall, .7),
        slab('wall_right', (-1.4, -1.55, ground), (1.15, -1.45, 2.1), wall, .7),
        slab('wall_left', (-1.4, 1.45, ground), (1.15, 1.55, 2.1), wall, .7),
        slab('wall_back', (-1.4, -1.8, ground), (-1.3, 1.8, 2.1), wall, .7),
        # Vintage pale-green gas stove on +y side of black table
        K.box('stove_body', (.22, .32, ground), (.95, 1.05, .04), stove, .008, 1),
        K.box('stove_back', (.86, .32, .04), (.95, 1.05, .36), stove, .006, 1),
        K.box('stove_grate', (.32, .40, .04), (.82, .96, .065), grate),
        # White panelled door behind the table (-y end)
        K.box('door', (.25, -1.44, ground), (1.02, -1.40, 1.35), door),
        # Overhead warm kitchen lights
        K.box('lamp_0', (.45, -.35, 1.96), (.85, .15, 2.02), lamp),
        K.box('lamp_1', (.00, -.60, 1.96), (.40, -.10, 2.02), lamp),
    ]
    cut_up(parts)
    return parts
