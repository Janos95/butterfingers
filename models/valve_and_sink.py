"""Rooms and objects (IRIS white units, steel sink kitchen, green kitchen, fire valve hall)."""
from math import radians
import bmesh
import bpy
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from models import kit as K, textures as T
from models.lab_tableware import _weave


def _grid_box(name, lo, hi, mat, step=.008):
    """Watertight closed box subdivided on all axes to at most `step` m so flat jaws never miss vertices (sunk)."""
    x0, y0, z0 = lo
    x1, y1, z1 = hi
    nx = max(1, int(np.ceil((x1 - x0) / step)))
    ny = max(1, int(np.ceil((y1 - y0) / step)))
    nz = max(1, int(np.ceil((z1 - z0) / step)))
    xs = np.linspace(x0, x1, nx + 1)
    ys = np.linspace(y0, y1, ny + 1)
    zs = np.linspace(z0, z1, nz + 1)
    bm = bmesh.new()
    verts = {}
    def v(i, j, k):
        key = (i, j, k)
        if key not in verts:
            verts[key] = bm.verts.new((float(xs[i]), float(ys[j]), float(zs[k])))
        return verts[key]
    # -z and +z faces
    for i in range(nx):
        for j in range(ny):
            bm.faces.new((v(i, j, 0), v(i, j + 1, 0), v(i + 1, j + 1, 0), v(i + 1, j, 0)))
            bm.faces.new((v(i, j, nz), v(i + 1, j, nz), v(i + 1, j + 1, nz), v(i, j + 1, nz)))
    # -y and +y faces
    for i in range(nx):
        for k in range(nz):
            bm.faces.new((v(i, 0, k), v(i + 1, 0, k), v(i + 1, 0, k + 1), v(i, 0, k + 1)))
            bm.faces.new((v(i, ny, k), v(i, ny, k + 1), v(i + 1, ny, k + 1), v(i + 1, ny, k)))
    # -x and +x faces
    for j in range(ny):
        for k in range(nz):
            bm.faces.new((v(0, j, k), v(0, j, k + 1), v(0, j + 1, k + 1), v(0, j + 1, k)))
            bm.faces.new((v(nx, j, k), v(nx, j + 1, k), v(nx, j + 1, k + 1), v(nx, j, k + 1)))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    ob = bpy.data.objects.new(name, me)
    bpy.context.collection.objects.link(ob)
    ob.data.materials.append(mat)
    return ob


def _valve_door_tex(path):
    """White painted metal door face with red 'FIRE DEPT. VALVE' lettering near the bottom."""
    w, h = 1024, 1024
    im = Image.new('RGB', (w, h), (222, 224, 222))
    d = ImageDraw.Draw(im)
    # Subtle bevel border line
    d.rectangle((14, 14, w - 15, h - 15), outline=(196, 198, 196), width=3)
    try:
        font = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf', 54)
    except OSError:
        font = ImageFont.load_default(52)
    text = 'FIRE DEPT. VALVE'
    bbox = d.textbbox((0, 0), text, font=font)
    tw = bbox[2] - bbox[0]
    d.text(((w - tw) // 2 - 40, int(h * 0.77)), text, fill=(148, 34, 24), font=font)
    im.save(path, quality=94)
    return path


@K.model
def valve_box(width=.650, height=.650, depth=.220, thick=.014):
    """Recessed white metal wall box for a fire department valve with a right-hinged door.
    Origin at bottom of piano hinge (0, 0, 0); +y into wall recess, -y into room, closed door along -x to -width."""
    white = K.material('valve_valve_white', (.78, .79, .78), .40)
    recess_mat = K.material('valve_valve_recess', (.64, .65, .64), .60)
    hinge_mat = K.material('valve_valve_hinge', (.52, .53, .54), .35, .75)
    handle_mat = K.material('valve_valve_handle', (.16, .16, .17), .40, .4)
    brass = K.material('valve_valve_brass', (.54, .44, .16), .35, .75)
    red = K.material('valve_valve_red', (.56, .08, .06), .45)
    steel = K.material('valve_valve_steel', (.48, .49, .50), .35, .80)
    face_tex = K.material('valve_valve_face', rough=.38, image=_valve_door_tex(K.TEX / 'valve_valve_door.png'))

    flange, ft = .046, .010
    parts = [
        # Outer white metal trim flange around opening (sits outside [-width-0.004, +0.004] x [-0.004, height+0.004])
        K.box('trim_top', (-width - flange, -.004, height + .004), (flange, .008, height + flange), white, .001, 1),
        K.box('trim_bot', (-width - flange, -.004, -flange), (flange, .008, -.004), white, .001, 1),
        K.box('trim_left', (-width - flange, -.004, -.0038), (-width - .004, .008, height + .0038), white, .001, 1),
        K.box('trim_right', (.005, -.004, -.0038), (flange, .008, height + .0038), white, .001, 1),
        # Recessed interior box walls
        K.box('box_back', (-width, depth, 0), (0, depth + .015, height), recess_mat),
        K.box('box_bot', (-width, .005, -.004), (0, depth, .002), recess_mat),
        K.box('box_top', (-width, .005, height - .002), (0, depth, height + .004), recess_mat),
        K.box('box_left', (-width - .004, .005, .0022), (-width + .002, depth, height - .0022), recess_mat),
        K.box('box_right', (-.002, .005, .0022), (.004, depth, height - .0022), recess_mat),
        # Piano hinge knuckle strip along x=0.002
        K.box('piano_hinge', (.0005, -.006, .008), (.005, .004, height - .008), hinge_mat, .001, 1),
    ]
    # Brass fire valve assembly fixed inside recess
    vx, vy = -width * 0.56, .125
    parts += [
        K.move(K.revolve('valve_flange', [(0, .002), (.042, .002), (.042, .016), (.024, .018), (.024, .090), (0, .090)], red, 28), (vx, vy, .002)),
        K.move(K.revolve('valve_body', [(0, .090), (.026, .090), (.036, .115), (.036, .205), (.022, .225), (.014, .225), (.014, .290), (0, .290)], brass, 28),
               (vx, vy, .002)),
        K.move(K.revolve('valve_cap', [(0, 0), (.036, 0), (.038, .012), (.034, .022), (0, .022)], steel, 24), (vx + .035, vy - .015, .165), (90, 0, -25)),
        K.move(K.revolve('valve_wheel', [(.038, -.007), (.054, -.007), (.054, .007), (.038, .007)], red, 32), (vx, vy, .295)),
        K.move(K.box('wheel_spoke_a', (-.044, -.005, -.004), (.044, .005, .004), red), (vx, vy, .295)),
        K.move(K.box('wheel_spoke_b', (-.005, -.044, -.004), (.005, .044, .004), red), (vx, vy, .295)),
    ]

    # Hinged door leaf in its own local frame around hinge axis (0, 0, 0):
    # Closed at q=0 along -x, front face at y=-thick-0.002, back face at y=-0.002.
    # Positive q around +z swings door outward into -y (toward the room/arm).
    door = K.box('door', (-width + .002, -thick - .002, .002), (-.005, -.002, height - .002), white, .0015, 1)
    K.paint(door, face_tex, lambda c, n: n.y < -.7)
    uv = (door.data.uv_layers.get('UVMap') or door.data.uv_layers.new(name='UVMap')).data
    for f in door.data.polygons:
        if f.normal.y < -.7:
            for li in f.loop_indices:
                p = door.data.vertices[door.data.loops[li].vertex_index].co
                u = (p.x - (-width + .002)) / (width - .007)
                v = (p.z - .002) / (height - .004)
                uv[li].uv = (u, v)
    # Cam-latch L-handle on front face near left edge (x=-0.592, z=0.255)
    hx, hz = -width + .058, .255
    stem = K.move(K.revolve('h_stem', [(0, 0), (.008, 0), (.007, .026), (0, .026)], handle_mat, 16), (hx, -thick - .002, hz), (90, 0, 0))
    lever = K.move(K.box('h_lever', (-.007, -.006, -.058), (.007, .006, .008), handle_mat, .002, 1), (hx - .006, -thick - .025, hz - .004), (0, -14, 0))
    door = K.join(K.join(door, stem), lever)
    door.name = 'door'

    return parts + [door], {'door': K.hinged(door, (0., 0., 0.), (0., radians(96.)), 0., (0., 0., 1.))}


@K.model
def valve_hall(width=.650, height=.650, ground=-.88):
    """Hallway wall with recessed opening for valve_box, corner opening into a carpeted corridor on +x,
    electrical outlet below, and low bench with teal cushions on the left (-x). Origin matches valve_box."""
    wall = K.material('valve_hall_wall', (.66, .66, .61), .82)
    wall_bright = K.material('valve_hall_far', (.80, .81, .78), .80)
    trim = K.material('valve_baseboard', (.14, .13, .12), .55)
    carpet = K.material('valve_hall_carpet', rough=.96, image=_weave(K.TEX / 'valve_hall_carpet.jpg', [.14, .15, .17], [.08, .085, .095], 12))
    bench_mat = K.material('valve_bench', (.68, .69, .66), .85)
    teal = K.material('valve_pillow_teal', (.04, .34, .42), .90)
    outlet = K.material('valve_outlet', (.78, .79, .76), .45)
    lamp = K.material('valve_hall_lamp', (1., .98, .94), .5, emit=9.)

    h = 1.85
    xr = .155  # right wall corner (visible in cam2 just right of valve box)
    xl = -1.95
    fl = .048
    parts = [
        # Main front wall split into 4 pieces around the valve box trim (y in [0.002, 0.26])
        K.box('wall_top', (xl, .002, height + fl), (xr, .26, h), wall),
        K.box('wall_bot', (xl, .002, ground), (xr, .26, -fl), wall),
        K.box('wall_left', (xl, .002, -fl + .001), (-width - fl, .26, height + fl - .001), wall),
        K.box('wall_right', (fl, .002, -fl + .001), (xr, .26, height + fl - .001), wall),
        # Backing wall behind the flange overlap (y in [0.010, 0.26]) so there's no crack between trim and wall
        K.box('wall_back_t', (-width - fl, .010, height + .005), (fl, .26, height + fl), wall),
        K.box('wall_back_b', (-width - fl, .010, -fl), (fl, .26, -.005), wall),
        K.box('wall_back_l', (-width - fl, .010, -.004), (-width - .005, .26, height + .004), wall),
        K.box('wall_back_r', (.006, .010, -.004), (fl, .26, height + .004), wall),
        # Return wall into hallway past right corner
        K.box('wall_return', (xr - .02, .26, ground), (xr, 2.6, wall_y := h), wall),
        # Far sunlit hallway wall visible past the corner
        K.box('wall_far_hall', (.15, 2.55, ground), (2.6, 2.70, h), wall_bright),
        K.box('wall_hall_side', (2.50, -2.5, ground), (2.65, 2.70, h), wall_bright),
        # Left room wall and back enclosure behind arm
        K.box('wall_side_l', (xl - .12, -2.6, ground), (xl, .26, h), wall),
        K.box('wall_back_arm', (xl - .12, -2.72, ground), (2.65, -2.60, h), wall),
        # Floor and ceiling
        K.slab('floor', (xl - .12, -2.72, ground - .08), (2.65, 2.70, ground), carpet, .9, 0),
        K.box('ceiling', (xl - .12, -2.72, h), (2.65, 2.70, h + .08), wall_bright),
        # Dark baseboards
        K.box('base_front', (xl, -.004, ground + .001), (xr + .002, .003, ground + .10), trim),
        K.box('base_ret', (xr - .002, .002, ground + .001), (xr + .004, 2.56, ground + .10), trim),
        K.box('base_far', (.15, 2.54, ground + .001), (2.52, 2.552, ground + .10), trim),
        # Wall electrical outlet below the valve box
        K.box('outlet_plate', (-.36, -.003, -.47), (-.29, .003, -.36), outlet, .002, 1),
        # Low bench and teal cushions on the left (seen in cam1 bottom-left)
        K.box('bench_base', (-1.85, -.58, ground + .001), (-.72, -.02, -.42), bench_mat, .01, 2),
        K.move(K.box('pillow_a', (-.18, -.05, -.16), (.18, .05, .16), teal, .035, 3), (-.92, -.12, -.26), (-18, 0, 12)),
        K.move(K.box('pillow_b', (-.18, -.05, -.16), (.18, .05, .16), teal, .035, 3), (-1.28, -.16, -.26), (-15, 0, 22)),
        # Overhead light panels
        K.box('light_0', (-1.0, -1.2, h - .02), (-.2, -.4, h - .001), lamp, .004, 1),
        K.box('light_1', (0.6, 1.0, h - .02), (1.8, 2.0, h - .001), lamp, .004, 1),
        K.box('light_2', (-1.0, -2.2, h - .02), (0.4, -1.6, h - .001), lamp, .004, 1),
    ]
    K.cut_up(parts)
    return parts


def _birch_wood(path):
    """Warm honey-birch/oak cabinet door wood grain."""
    n = 768
    g1, g2 = T._noise(n, n, (48, 3), 41), T._noise(n, n, (190, 8), 42)
    return T._save(path, T._mix([.46, .28, .10], [.62, .41, .16], np.clip(.55 * g1 + .45 * g2, 0, 1)))


def _bar_handle(name, x0, x1, y_face, z, mat, r=.0055, stand=.030):
    """Horizontal chrome U-bar cabinet handle mounted on y=y_face, projecting into -y."""
    path = K.smooth([
        (x0, y_face + .001, z), (x0, y_face - stand + .006, z), (x0 + .006, y_face - stand, z),
        (x1 - .006, y_face - stand, z), (x1, y_face - stand + .006, z), (x1, y_face + .001, z),
    ], 4)
    return K.sweep(name, path, K.circle(r, 12), mat, up=(0, 0, 1))


@K.model
def valve_green_kitchen(door_w=.294, door_h=.598, thick=.018, ground=-.92, again=False):
    """IRIS office kitchen with sage-green side wall, stainless-steel counter, wooden lower cupboards,
    microwave, toaster, and paper towel roll. Origin at top-left hinge corner of the leftmost door (0, 0, 0);
    +x runs right along the counter, +y goes into the cabinet, -y toward the room/arm.
    again: measured a second time, with both cameras fitted together: a front 60 cm wide after the second door, the appliances where they stand, the first door turning about its
    outer edge as these hinges do."""
    wood = K.material('valve_cupboard_wood', rough=.38, image=_birch_wood(K.TEX / 'valve_cupboard_wood.jpg'))
    steel = K.material('valve_counter_steel', (.58, .59, .60), .28, .85)
    chrome = K.material('valve_chrome', (.76, .77, .78), .22, .92)
    green = K.material('valve_wall_green', (.26, .35, .26), .85)
    white = K.material('valve_cab_white', (.80, .81, .80), .50)
    tile = K.material('valve_floor_tile', (.52, .53, .52), .55)
    black = K.material('valve_app_black', (.03, .03, .035), .35)
    gloss = K.material('valve_app_gloss', (.015, .016, .018), .10)
    solo_g = K.material('valve_solo_green', (.06, .34, .18), .55)
    dark = K.material('valve_plinth_dark', (.18, .18, .18), .60)
    lamp = K.material('valve_kit_lamp', (1., .98, .95), .5, emit=9.)

    parts = []
    # Stainless steel countertop (z in [+0.004, +0.036], flush with closed doors at y=-0.018)
    parts += [
        K.box('counter_top', (-.015, -.019, .004), (2.20, .64, .036), steel, .002, 2),
        K.box('splash_left', (-.015, -.043 if again else -.019, .0362), (.002, .64, .145 if again else .165), steel, .001, 1),
        K.box('splash_back', (.0022, .622, .0362), (2.20, .64, .165), steel, .001, 1),
    ]
    # Cabinet carcase behind door 1 (open cavity x in [0.002, door_w], y in [0.006, 0.62])
    parts += [
        K.box('cab_side_l', (-.015, .006, ground + .10), (.001, .62, .0035), white),
        K.box('cab_div_1', (door_w - .002, .006, ground + .10), (door_w + .016, .62, .0035), white),
        K.box('cab_back', (.0012, .59, ground + .10), (2.20, .62, .0035), white),
        K.box('cab_bot', (.0012, .006, -door_h - .015), (2.20, .589, -door_h + .002), white),
        K.box('cab_shelf_1', (.0012, .045, -.255), (door_w - .0022, .589, -.238), white),
        K.box('cab_shelf_2', (.0012, .045, -.465), (door_w - .0022, .589, -.448), white),
        # Green/white SOLO box tilted on upper shelf
        K.move(K.box('solo_box', (-.08, -.06, -.03), (.08, .06, .03), white, .002, 1), (.14, .22, -.16), (12, -32, 18)),
        K.move(K.box('solo_stripe', (-.06, -.0605, -.02), (.06, .0605, .02), solo_g), (.14, .22, -.16), (12, -32, 18)),
        # Carcase for remaining closed cabinets and plinth
        K.box('cab_rest', (door_w + .0162, .004, -door_h - .015), (2.20, .589, .0035), white),
        K.box('plinth', (-.015, .012 if again else .055, ground + .001), (2.20, .62, -door_h - .0152), dark),
    ]
    # Fixed wooden doors 2..6 to the right of door 1
    pitch = door_w + .003
    for i in range(1, 6):
        x0, x1 = i * pitch, i * pitch + door_w
        if again:
            x0, x1 = [(pitch, pitch + door_w), (2 * pitch, 2 * pitch + .597), (2 * pitch + .6, 3 * pitch + .597),
                      (3 * pitch + .6, 4 * pitch + .597), (4 * pitch + .6, 2.20)][i - 1]
        parts.append(K.box_uv(K.box(f'door_{i+1}', (x0, -thick, -door_h), (x1, -.001, -.001), wood, .0015, 1), .6))
        hx0, hx1 = (x0 + .035, x0 + .195) if i % 2 == 1 else (x1 - .195, x1 - .035)
        if again:
            hx0, hx1 = [(.334, .494), (.813, .979), (x0 + .035, x0 + .195), (x1 - .195, x1 - .035), (x0 + .035, x0 + .195)][i - 1]
        parts.append(_bar_handle(f'handle_{i+1}', hx0, hx1, -thick, -.042 if again else -.038, chrome, stand=.021 if again else .030))

    first = len(parts)
    # Appliances on the counter: microwave, toaster, paper towel roll
    parts += [
        K.box('mw_body', (.035, .17, .0365), (.485, .56, .305), black, .005, 2),
        K.box('mw_trim', (.035, .158, .042), (.410, .170, .092), steel, .002, 1),
        K.box('mw_glass', (.042, .160, .094), (.405, .170, .295), gloss, .002, 1),
        K.box('mw_panel', (.412, .160, .042), (.482, .170, .295), black, .002, 1),
        K.box('toaster_body', (.515, .20, .0365), (.785, .49, .225), steel, .012, 2),
        K.box('toaster_front', (.525, .192, .046), (.775, .202, .210), black, .006, 2),
        K.move(K.revolve('paper_towel', [(0, 0), (.068, 0), (.068, .275), (.022, .275), (.022, .005), (0, .005)], white, 32), (.92, .24, .0365)),
    ]
    if again:                                             # the microwave stands 6 degrees askew, the toaster and the roll further right and back
        del parts[first:first + 4]
        parts += [K.move(ob, (.037, .133, .0365), (0, 0, 6.2)) for ob in (
            K.box('mw_body', (0, .012, 0), (.478, .39, .285), black, .005, 2), K.box('mw_trim', (0, 0, .005), (.385, .0115, .058), steel, .002, 1),
            K.box('mw_glass', (.007, .002, .060), (.382, .0115, .275), gloss, .002, 1),
            K.box('mw_panel', (.387, .002, .005), (.475, .0115, .275), black, .002, 1),
            K.box('mw_label_0', (.399, .0008, .187), (.465, .0021, .222), white), K.box('mw_label_1', (.399, .0008, .095), (.465, .0021, .123), white))]
        K.move(parts[first], (.035, .02, 0))
        K.move(parts[first + 1], (.035, .02, 0))
        parts[first + 2] = K.move(K.revolve('paper_towel', [(0, 0), (.063, 0), (.063, .20), (.022, .20), (.022, .005), (0, .005)], white, 32),
                                  (.94, .355, .0365))
    # Room walls, floor, ceiling, lights
    h = 1.95
    parts += [
        K.box('wall_left', (-.14, -2.5, ground), (-.016, .66, h), green),
        K.box('wall_back', (-.14, .641, ground), (2.40, .78, h), white),
        K.box('wall_right', (2.21, -2.5, ground), (2.40, .66, h), white),
        K.box('wall_behind', (-.14, -2.62, ground), (2.40, -2.50, h), green),
        K.box('base_left', (-.0158, -2.5, ground + .001), (-.008, -.016, ground + .10), dark),
        K.slab('floor', (-.14, -2.62, ground - .08), (2.40, .78, ground), tile, .9, 0),
        K.box('ceiling', (-.14, -2.62, h), (2.40, .78, h + .08), white),
        K.box('light_0', (.2, -.8, h - .02), (1.0, -.2, h - .001), lamp, .004, 1),
        K.box('light_1', (1.2, -.8, h - .02), (2.0, -.2, h - .001), lamp, .004, 1),
    ]
    K.cut_up(parts)

    # Hinged Door 1 in its local frame around hinge at (0, 0, 0):
    # Closed at q=0 along +x; axis=[0, 0, -1] swings door outward into -y (toward arm) for q > 0.
    # Dense vertices on the upper door leaf (~8 mm grid) prevent flat jaws from sinking in unnoticed.
    leaf_lo = K.box_uv(K.box('door_leaf_lo', (.003, -thick, -door_h), (door_w - .002, -.001, -.110), wood, .0015, 1), .6)
    leaf_hi = K.box_uv(_grid_box('door_leaf_hi', (.003, -thick, -.1102), (door_w - .002, -.001, -.001), wood, step=.008), .6)
    hndl = _bar_handle('door_handle', door_w - .185, door_w - .025, -thick, -.058, chrome, stand=.024)
    door = K.join(K.join(leaf_lo, leaf_hi), hndl)
    door.name = 'door'
    pin = (0., -.016, 0.) if again else (0., 0., 0.)
    K.move(door, tuple(-x for x in pin))
    return parts + [door], {'door': K.hinged(door, pin, (0., radians(105.)), 0., (0., 0., -1.))}


@K.model
def white_sink_kitchen(drawer_open=0., plate=True, rack_box=False, ground=-.96):
    """IRIS white office kitchen with stainless steel sink, swivel chrome faucet, white wire dish drying rack,
    plates, and top-left sliding drawer. Origin on the white countertop under the faucet base (0, 0, 0);
    +x runs right along the counter, +y into the back wall, -y toward the arm/room, z = 0 is the counter surface."""
    white = K.material('valve_sink_white', (.82, .83, .81), .42)
    wall = K.material('valve_sink_wall', (.74, .75, .72), .82)
    steel = K.material('valve_sink_steel', (.58, .59, .60), .24, .88)
    chrome = K.material('valve_sink_chrome', (.78, .79, .80), .18, .94)
    wood_in = K.material('valve_drw_wood', rough=.45, image=_birch_wood(K.TEX / 'valve_cupboard_wood.jpg'))
    rack_w = K.material('valve_rack_white', (.86, .87, .86), .35)
    blue_lbl = K.material('valve_rack_blue', (.42, .68, .82), .55)
    plate_w = K.material('valve_plate_white', (.86, .86, .84), .18)
    dark = K.material('valve_sink_dark', (.14, .14, .15), .50)
    black = K.material('valve_sink_black', (.03, .03, .035), .35)
    teal = K.material('valve_sink_teal', (.08, .28, .48), .45)
    yellow = K.material('valve_sink_yellow', (.84, .76, .12), .45)
    tile = K.material('valve_sink_floor', (.48, .49, .48), .55)
    lamp = K.material('valve_sink_lamp', (1., .98, .95), .5, emit=9.)

    # Countertop: z in [-0.036, 0.000], y in [-0.542, +0.095], x in [-1.15, +1.05], with rectangular cutout for sink
    # Sink cutout: x in [-0.300, +0.255], y in [-0.402, -0.075]
    sx0, sx1, sy0, sy1, sd = -.300, .255, -.402, -.075, -.180
    cy0, cy1 = -.542, .095
    parts = [
        K.box('ctr_left', (-1.15, cy0, -.036), (sx0, cy1, 0.), white, .0015, 1),
        K.box('ctr_right', (sx1, cy0, -.036), (1.05, cy1, 0.), white, .0015, 1),
        K.box('ctr_front', (sx0 + .0002, cy0, -.036), (sx1 - .0002, sy0, 0.), white, .0015, 1),
        K.box('ctr_back', (sx0 + .0002, sy1, -.036), (sx1 - .0002, cy1, 0.), white, .0015, 1),
        # White backsplash along back wall
        K.box('backsplash', (-1.15, cy1 - .016, .0002), (1.05, cy1, .102), white, .001, 1),
        # Stainless steel sink basin (4 walls + floor + drain + thin rim)
        K.box('sink_bot', (sx0, sy0, sd - .008), (sx1, sy1, sd), steel),
        K.box('sink_wl', (sx0, sy0, sd), (sx0 + .008, sy1, .002), steel),
        K.box('sink_wr', (sx1 - .008, sy0, sd), (sx1, sy1, .002), steel),
        K.box('sink_wf', (sx0 + .0082, sy0, sd), (sx1 - .0082, sy0 + .008, .002), steel),
        K.box('sink_wb', (sx0 + .0082, sy1 - .008, sd), (sx1 - .0082, sy1, .002), steel),
        K.move(K.revolve('sink_drain', [(0, .0002), (.042, .0002), (.042, .003), (.030, .003), (.030, .001), (0, .001)], dark, 24), (-.02, -.24, sd)),
        # Faucet fixed base cylinder + top handle + soap pump right of tap
        K.move(K.revolve('tap_base', [(0, 0), (.027, 0), (.027, .016), (.023, .018), (.023, .148), (.018, .152), (0, .152)], chrome, 28), (0, 0, .0002)),
        K.move(K.box('tap_lever', (-.010, -.005, .145), (.010, .065, .156), chrome, .002, 1), (0, 0, 0), (0, 0, 20)),
        K.move(K.revolve('soap_can', [(0, 0), (.030, 0), (.030, .115), (.018, .135), (.018, .152), (0, .152)], white, 24), (-.11, .025, .0002)),
        K.move(K.revolve('soap_cap', [(0, 0), (.017, 0), (.017, .022), (0, .022)], yellow, 20), (-.11, .025, .1522)),
        # Silver coffee carafes on right counter
        K.move(K.revolve('carafe_1', [(0, 0), (.065, 0), (.068, .06), (.052, .15), (.048, .185), (0, .185)], steel, 28), (.42, -.14, .0002)),
        K.move(K.revolve('carafe_2', [(0, 0), (.060, 0), (.062, .06), (.048, .14), (.045, .175), (0, .175)], steel, 28), (.64, -.10, .0002)),
        # Wall paper-towel dispenser & soap dispenser above back wall
        K.box('towel_disp', (-.60, .01, .28), (-.26, .095, .62), steel, .01, 2),
        K.box('soap_disp', (.18, .01, .25), (.32, .095, .52), black, .01, 2),
    ]
    if plate:
        parts.append(K.move(K.revolve('sink_plate', [(0, .004), (.075, .004), (.115, .018), (.115, .022), (.075, .008), (0, .008)], plate_w, 36),
                            (.10, -.25, sd + .001)))
    if rack_box:
        # Clear container resting in left sink during tap recording
        parts.append(K.move(K.box('sink_box', (-.07, -.05, 0), (.07, .05, .09), K.material('valve_clear_pale', (.80, .82, .83), .35), .005, 1),
                            (-.16, -.26, sd + .001), (0, 0, 22)))

    # White wire dish drying rack on left counter: x in [-0.95, -0.49], y in [-0.335, -0.05]
    rx0, rx1, ry0, ry1 = -.95, -.49, -.335, -.05
    parts += [
        # Plastic drain tray base + white front skirt panel with blue label
        K.box('rack_tray', (rx0, ry0, .0002), (rx1, ry1, .014), rack_w, .002, 1),
        K.box('rack_skirt', (rx0, ry0, .0142), (rx1, ry0 + .014, .098), rack_w, .002, 1),
        K.box('rack_label', (rx0 + .12, ry0 - .001, .028), (rx0 + .28, ry0 + .001, .084), blue_lbl),
        # Top wire perimeter + vertical corner wires + back wire wall
        K.box('rack_top_b', (rx0, ry1 - .006, .125), (rx1, ry1, .131), rack_w),
        K.box('rack_top_l', (rx0, ry0, .125), (rx0 + .006, ry1, .131), rack_w),
        K.box('rack_top_r', (rx1 - .006, ry0, .125), (rx1, ry1, .131), rack_w),
        K.box('rack_top_f', (rx0, ry0, .098), (rx1, ry0 + .006, .104), rack_w),
        # Stacked white ceramic plates inside the right side of the dish rack (supporting pitcher at z~0.108)
        K.move(K.revolve('rack_plates', [(0, 0), (.115, .005), (.120, .018), (.118, .0935), (.085, .0935), (0, .0935)], plate_w, 32), (-.64, -.21, .0145)),
        # Blue jar left of rack
        K.move(K.revolve('blue_jar', [(0, 0), (.038, 0), (.038, .095), (0, .095)], teal, 24), (-1.03, -.42, .0002)),
    ]
    for wx in np.linspace(rx0 + .004, rx1 - .004, 8):
        parts.append(K.box(f'rack_post_b_{wx:.2f}', (wx - .0025, ry1 - .005, .0142), (wx + .0025, ry1, .125), rack_w))

    # Lower white cabinets: open bay for top-left drawer at x in [-0.960, -0.575], z in [-0.142, -0.038]
    dx0, dx1, dz0, dz1 = -.960, -.575, -.142, -.038
    parts += [
        # Lower drawer & cabinet panels below top-left drawer
        K.box('cab_left_low', (dx0, cy0 + .002, ground + .08), (dx1, cy1, dz0 - .002), white, .001, 1),
        K.box('cab_far_left', (-1.15, cy0 + .002, ground + .08), (dx0 - .002, cy1, -.0362), white),
        # Drawer housing sides & back (open cavity behind drawer x in [dx0, dx1], z in [dz0, dz1], y in [-0.54, +0.05])
        K.box('drw_bay_back', (dx0, .02, dz0), (dx1, cy1, -.0362), white),
        # Cabinets under sink & right side
        K.box('cab_under_sink', (dx1 + .002, cy0 + .002, ground + .08), (1.05, cy1, -.190), white),
        K.box('cab_sink_front', (dx1 + .002, cy0 + .002, -.190), (1.05, sy0 - .005, -.0362), white),
        K.box('cab_sink_r', (sx1 + .005, sy0 - .005, -.190), (1.05, cy1, -.0362), white),
        K.box('cab_sink_l', (dx1 + .002, sy0 - .005, -.190), (sx0 - .005, cy1, -.0362), white),
        K.box('plinth', (-1.15, cy0 + .05, ground + .001), (1.05, cy1, ground + .080), dark),
        # Chrome cabinet handles under sink & lower drawers
        _bar_handle('h_drw2', dx0 + .12, dx1 - .12, cy0 + .002, -.20, chrome, stand=.026),
        _bar_handle('h_drw3', dx0 + .12, dx1 - .12, cy0 + .002, -.34, chrome, stand=.026),
        K.box('h_sink_l', (-.055, cy0 - .025, -.34), (-.044, cy0 + .002, -.18), chrome, .002, 1),
        K.box('h_sink_r', (.015, cy0 - .025, -.34), (.026, cy0 + .002, -.18), chrome, .002, 1),
    ]
    # Room walls, floor, ceiling, upper cabinets, lights
    h = 1.95
    parts += [
        K.box('wall_back', (-1.8, cy1 + .002, ground), (1.8, cy1 + .12, h), wall),
        K.box('wall_left', (-1.8, -2.5, ground), (-1.16, cy1 + .12, h), wall),
        K.box('wall_right', (1.06, -2.5, ground), (1.8, cy1 + .12, h), wall),
        K.box('wall_behind', (-1.8, -2.62, ground), (1.8, -2.50, h), wall),
        K.box('upper_cab_l', (-1.15, -.22, .56), (-.62, cy1, 1.35), white, .002, 1),
        K.box('upper_cab_r', (.38, -.22, .56), (1.05, cy1, 1.35), white, .002, 1),
        K.slab('floor', (-1.8, -2.62, ground - .08), (1.8, cy1 + .12, ground), tile, .9, 0),
        K.box('ceiling', (-1.8, -2.62, h), (1.8, cy1 + .12, h + .08), white),
        K.box('light_0', (-.8, -1.0, h - .02), (.0, -.3, h - .001), lamp, .004, 1),
        K.box('light_1', (.2, -1.0, h - .02), (1.0, -.3, h - .001), lamp, .004, 1),
    ]
    K.cut_up(parts)

    # Joint 1: Swivel chrome spout (hinge around +z at (0, 0, 0); q=0 points straight toward -y; +q turns RIGHT toward +x)
    spout_path = K.smooth([
        (0, -.018, .082), (0, -.065, .105), (0, -.135, .128), (0, -.198, .148), (0, -.240, .156), (0, -.254, .148), (0, -.257, .126),
    ], 5)
    spout = K.sweep('tap', spout_path, K.circle(.012, 24), chrome, up=(0, 0, 1))
    spout.name = 'tap'

    # Joint 2: Top-left sliding drawer (axis=[0, -1, 0], q=0 recessed 18 mm under counter overhang, q>0 pulled out toward -y)
    dy_f = cy0 + .018
    d_front = _grid_box('drw_front', (dx0 + .002, dy_f, dz0 + .002), (dx1 - .002, dy_f + .018, dz1 - .002), white, step=.010)
    d_hndl = _bar_handle('drw_handle', dx0 + .12, dx1 - .12, dy_f, dz0 + .035, chrome, stand=.022)
    # Wooden open drawer box behind front face (floor at dz0+0.008, walls 12 mm thick, 38 cm deep)
    bx0, bx1, by0, by1 = dx0 + .018, dx1 - .018, dy_f + .0182, dy_f + .40
    bz0, bz1 = dz0 + .006, dz1 - .014
    d_bot = K.box_uv(K.box('drw_bot', (bx0, by0, bz0), (bx1, by1, bz0 + .010), wood_in), .5)
    d_wl = K.box_uv(K.box('drw_wl', (bx0, by0, bz0 + .0102), (bx0 + .012, by1, bz1), wood_in), .5)
    d_wr = K.box_uv(K.box('drw_wr', (bx1 - .012, by0, bz0 + .0102), (bx1, by1, bz1), wood_in), .5)
    d_wb = K.box_uv(K.box('drw_wb', (bx0 + .0122, by1 - .012, bz0 + .0102), (bx1 - .0122, by1, bz1), wood_in), .5)
    drawer = d_front
    for p in (d_hndl, d_bot, d_wl, d_wr, d_wb):
        drawer = K.join(drawer, p)
    drawer.name = 'drawer'

    joints = {
        'tap': K.hinged(spout, (0., 0., 0.), (radians(-80.), radians(80.)), 0., (0., 0., 1.)),
        'drawer': dict(joint='slide', axis=[0., -1., 0.], limits=[0., .25], q0=float(drawer_open)),
    }
    return parts + [spout, drawer], joints


@K.model
def valve_tongs():
    """Black rigid plastic kitchen tongs, 215 mm long along +x; narrow 9 mm rear stem at x in [-0.075, +0.015]
    splitting into two angled arms to x = +0.140. Origin at grip point, z = 0 on table."""
    black = K.material('valve_tongs_black', (.025, .025, .028), .38)
    # Rear gripped stem with 4.5 mm vertex spacing so jaws never sink in unnoticed
    stem = _grid_box('tongs_stem', (-.065, -.0045, 0.), (.020, .0045, .018), black, step=.0045)
    # Two V-arms extending forward (+x) and spreading outward to ±38 mm
    arm_l = K.move(K.box('tongs_arm_l', (0., -.004, .001), (.135, .004, .017), black, .001, 1), (.015, .003, 0.), (0, 0, 14))
    arm_r = K.move(K.box('tongs_arm_r', (0., -.004, .001), (.135, .004, .017), black, .001, 1), (.015, -.003, 0.), (0, 0, -14))
    tongs = K.join(K.join(stem, arm_l), arm_r)
    tongs.name = 'tongs'
    return [tongs]


@K.model
def clear_pitcher():
    """Translucent frosted plastic container/pitcher (~160x105x100 mm) lying on its side with open mouth toward +x.
    Solid pale-grey material (no transparency in renderer). Top rim has 5.5 mm wall with 4.5 mm vertex spacing."""
    pale = K.material('valve_pitcher_pale', (.82, .84, .85), .32)
    green = K.material('valve_pitcher_lbl', (.26, .48, .28), .55)
    L, w, h, t = .160, .105, .095, .0055
    # Closed base at x=-L/2, open mouth at x=+L/2; top wall (gripped by jaws!) is _grid_box with 4.5 mm spacing
    bot = K.box('p_bot', (-L / 2, -w / 2, 0.), (L / 2, w / 2, t), pale)
    back = K.box('p_back', (-L / 2, -w / 2, t + .0002), (-L / 2 + t, w / 2, h - t - .0002), pale)
    wl = K.box('p_wl', (-L / 2 + t + .0002, w / 2 - t, t + .0002), (L / 2, w / 2, h - t - .0002), pale)
    wr = K.box('p_wr', (-L / 2 + t + .0002, -w / 2, t + .0002), (L / 2, -w / 2 + t, h - t - .0002), pale)
    top = _grid_box('p_top', (-L / 2, -w / 2, h - t), (L / 2, w / 2, h), pale, step=.005)
    lbl = K.box('p_lbl', (-.025, -w / 2 - .0006, .025), (.025, -w / 2, .068), green)
    ob = top
    for p in (bot, back, wl, wr, lbl):
        ob = K.join(ob, p)
    ob.name = 'pitcher'
    return [ob]


# ---------------------------------------------------------------------------
# Room D (2023-05-18): White kitchen unit with top-right drawer & mint lid
# ---------------------------------------------------------------------------
@K.model
def valve_white_unit(drawer_open=.0, cup_on_right=False, ground=-.88, bar_h=.004, rows=0):
    """White office kitchen counter unit (IRIS 2023-05-18).
    Origin on countertop directly above closed top drawer center; +y into counter/wall, -y out toward arm,
    +x right along counter edge, -x left toward sink. Top drawer slides along -y (`drawer` joint, 0..0.34 m).
    bar_h: how thick its handle's bar is; rows: how many rows of points the bar has along its length, so that jaws do not sink into its edges."""
    white = K.material('valve_wu_white', (.84, .84, .82), .48)
    ctr_w = K.material('valve_wu_ctr', (.87, .87, .85), .36)
    wall = K.material('valve_wu_wall', (.74, .75, .72), .82)
    wood_in = K.material('valve_wu_wood_in', rough=.65, image=K.TEX / 'oak_ply.jpg')
    floor_m = K.material('valve_wu_floor', rough=.72, image=K.TEX / 'epoxy_grey.jpg')
    chrome = K.material('valve_wu_chrome', (.76, .78, .80), .20, .88)
    steel = K.material('valve_wu_steel', (.58, .60, .62), .30, .80)
    teal = K.material('valve_wu_teal', (.20, .52, .56), .38)
    cyan = K.material('valve_wu_cyan', (.05, .64, .78), .34)
    black = K.material('valve_wu_black', (.05, .05, .05), .45)
    orange = K.material('valve_wu_orange', (.82, .28, .06), .35)
    wood_h = K.material('valve_wu_woodh', (.54, .39, .24), .62)
    poster_m = K.material('valve_wu_poster', (.68, .66, .64), .75)
    lamp = K.material('valve_wu_lamp', (1., .98, .95), .5, emit=9.)

    # Countertop: x in [-0.85, +0.24], y in [0.0, +0.64], z in [-0.034, 0.0]
    cx0, cx1, cy0, cy1 = -.85, .24, .0, .64
    dx0, dx1, dz0, dz1 = -.21, .21, -.220, -.042
    parts = [
        K.box('counter', (cx0, cy0, -.034), (cx1, cy1, .0), ctr_w, .002, 1),
        # Lower white cabinet body (open cavity for top drawer x in [dx0, dx1], z in [dz0, dz1])
        K.box('cab_left', (cx0, cy0 + .004, ground + .08), (dx0 - .002, cy1, -.0342), white, .001, 1),
        K.box('cab_below', (dx0, cy0 + .004, ground + .08), (dx1, cy1, dz0 - .002), white, .001, 1),
        K.box('cab_right_wall', (dx1 + .002, cy0 + .004, ground + .08), (cx1 - .002, cy1, -.0342), white, .001, 1),
        K.box('drw_bay_back', (dx0, .46, dz0), (dx1, cy1, -.0342), white),
        K.box('plinth', (cx0, cy0 + .06, ground + .001), (cx1 - .002, cy1, ground + .08), black),
        # Lower drawer handles below the top drawer
        _bar_handle('h_low1', -.08, .08, cy0 + .004, -.31, chrome, stand=.024),
        _bar_handle('h_low2', -.08, .08, cy0 + .004, -.50, chrome, stand=.024),
        # Sink steel rim left of counter
        K.box('sink_left', (-1.40, cy0, -.034), (cx0 - .002, cy1, .0), steel),
        # Countertop props (all clear of lid drop spot (-0.115, +0.075))
        # Teal bowl at (-0.30, +0.22)
        K.move(K.revolve('teal_bowl', [(0, 0), (.052, 0), (.072, .055), (.068, .055), (.048, .006), (0, .006)], teal, 28), (-.30, .22, .0002)),
        # Ping-pong paddle at (-0.43, +0.12)
        K.move(K.revolve('paddle_head', [(0, 0), (.072, 0), (.072, .012), (0, .012)], black, 28), (-.43, .12, .0002)),
        K.move(K.box('paddle_hndl', (.065, -.013, .0002), (.160, .013, .015), wood_h, .003, 1), (-.43, .12, 0.), (0, 0, -18)),
        # Silver coffee carafe with orange lid at (-0.30, +0.47)
        K.move(K.revolve('carafe', [(0, 0), (.068, 0), (.072, .06), (.052, .15), (.046, .175), (0, .175)], steel, 28), (-.30, .47, .0002)),
        K.move(K.revolve('carafe_lid', [(0, 0), (.045, 0), (.045, .026), (0, .026)], orange, 24), (-.30, .47, .1752)),
        # Mini black "LANDFILL ONLY" bin at (-0.01, +0.28)
        K.move(K.box('mini_bin', (-.052, -.045, .0002), (.052, .045, .115), black, .004, 1), (-.01, .28, 0.), (0, 0, -8)),
        # Upper white wall cabinets
        K.box('upper_cab_l', (-1.35, .28, .48), (-.12, cy1, 1.25), white, .002, 1),
        K.box('upper_cab_r', (-.10, .28, .48), (.32, cy1, 1.25), white, .002, 1),
        K.box('uc_h1', (-.45, .258, .54), (-.31, .278, .550), chrome),
        K.box('uc_h2', (-.45, .258, .62), (-.31, .278, .630), chrome),
        # Room walls, right poster, floor, ceiling, lights
        K.box('wall_back', (-1.8, cy1 + .002, ground), (1.4, cy1 + .12, 1.95), wall),
        K.box('wall_right', (.25, -2.0, ground), (.37, cy1 + .12, 1.95), wall),
        K.box('poster', (.244, -.45, .15), (.250, .40, .82), poster_m),
        K.box('wall_left', (-1.8, -2.0, ground), (-1.42, cy1 + .12, 1.95), wall),
        K.box('wall_behind', (-1.8, -2.12, ground), (1.4, -2.00, 1.95), wall),
        K.slab('floor', (-1.8, -2.12, ground - .08), (1.4, cy1 + .12, ground), floor_m, .9, 0),
        K.box('ceiling', (-1.8, -2.12, 1.95), (1.4, cy1 + .12, 2.03), white),
        K.box('light_0', (-.9, -.9, 1.93), (-.1, -.2, 1.949), lamp, .004, 1),
        K.box('light_1', (.1, -.9, 1.93), (.8, -.2, 1.949), lamp, .004, 1),
    ]
    # Bright cyan plastic cup (different spot in open vs lid recordings)
    cup_xy = (-.14, .18) if cup_on_right else (-.50, .32)
    parts.append(K.move(K.revolve('cyan_cup', [(0, 0), (.030, 0), (.042, .115), (.039, .115), (.028, .005), (0, .005)], cyan, 24),
                        (cup_xy[0], cup_xy[1], .0002)))
    K.cut_up(parts)

    # Top sliding drawer (axis=[0, -1, 0], q=0 flush at y=-0.008, q>0 pulled out toward -y)
    dy_f = -.008
    d_front = K.box('wu_drw_front', (dx0 + .002, dy_f, dz0 + .002), (dx1 - .002, dy_f + .018, dz1 - .002), white, .001, 1)
    # Horizontal stainless bar handle centered at z = -0.128 (bar_h=.014 matches 14.6 mm recorded jaw width!)
    bh = float(bar_h) / 2.
    d_hbar = K.box('wu_drw_hbar', (-.085, dy_f - .025, -.128 - bh), (.085, dy_f - .019, -.128 + bh), chrome)
    if rows:
        ring = [(u, v) for u, v in ((-.025, -bh+.0006), (-.0244, -bh), (-.0196, -bh), (-.019, -bh+.0006), (-.019, bh-.0006),
                 (-.0196, bh), (-.0244, bh), (-.025, bh-.0006))]
        d_hbar = K.loft('wu_drw_hbar', [[(-.085+.170*i/rows, dy_f+u, -.128+v) for u, v in ring] for i in range(rows+1)], chrome)
    d_hst_l = K.box('wu_drw_hstl', (-.085, dy_f - .019, -.128 - bh), (-.076, dy_f + .0002, -.128 + bh), chrome)
    d_hst_r = K.box('wu_drw_hstr', (.076, dy_f - .019, -.128 - bh), (.085, dy_f + .0002, -.128 + bh), chrome)
    # Wooden open drawer box behind front face: floor at z = -0.184 (matches lid pick z=-0.130 = -0.184 + 0.054)
    bx0, bx1, by0, by1 = dx0 + .018, dx1 - .018, dy_f + .0182, dy_f + .44
    bz0, bz1 = -.194, -.068
    d_bot = K.box_uv(K.box('wu_drw_bot', (bx0, by0, bz0), (bx1, by1, bz0 + .010), wood_in), .5)
    d_wl = K.box_uv(K.box('wu_drw_wl', (bx0, by0, bz0 + .0102), (bx0 + .012, by1, bz1), wood_in), .5)
    d_wr = K.box_uv(K.box('wu_drw_wr', (bx1 - .012, by0, bz0 + .0102), (bx1, by1, bz1), wood_in), .5)
    d_wb = K.box_uv(K.box('wu_drw_wb', (bx0 + .0122, by1 - .012, bz0 + .0102), (bx1 - .0122, by1, bz1), wood_in), .5)
    drawer = d_front
    for p in (d_hbar, d_hst_l, d_hst_r, d_bot, d_wl, d_wr, d_wb):
        drawer = K.join(drawer, p)
    drawer.name = 'drawer'

    joints = {'drawer': dict(joint='slide', axis=[0., -1., 0.], limits=[0., .35], q0=float(drawer_open))}
    return parts + [drawer], joints


@K.model
def mint_lid():
    """Pale mint-white round lid/juicer cover (~90 mm base diameter, 70 mm tall) with central dome/knob
    ~44.6 mm diameter at grip height (matches 44.9 mm measured DROID jaw width)."""
    mint = K.material('mint_lid', (.80, .86, .81), .32)
    prof = [
        (0., 0.), (.044, 0.), (.045, .005), (.044, .012), (.038, .014),
        (.026, .018), (.0228, .028), (.0223, .036),
        (.0223, .042), (.0223, .048), (.0223, .054), (.0224, .060), (.0210, .065),
        (.015, .069), (.006, .071), (0., .071),
    ]
    ob = K.revolve('lid', prof, mint, 24)
    return [ob]


# ---------------------------------------------------------------------------
# Room E (2023-05-25): White lab bench with recessed outlet slots, wooden drawer
# ---------------------------------------------------------------------------
@K.model
def white_lab_bench(drawer_open=.275, book=True, teal_box=True, stapler=True, ground=-.96, drw_bot=-.158):
    """White laboratory bench with two recessed dark outlet slots, wooden top drawer, and white cabinets (IRIS 2023-05-25).
    Origin on countertop front edge centered above the drawer; +y into bench (closing), -y out toward arm,
    +x right along bench toward book & outlet slots. `drawer` joint slides along -y (0..0.34 m)."""
    white = K.material('valve_lb_white', (.84, .85, .84), .46)
    ctr_w = K.material('valve_lb_ctr', (.86, .87, .86), .36)
    wall = K.material('valve_lb_wall', (.74, .76, .71), .82)
    wood_in = K.material('valve_lb_wood_in', rough=.65, image=K.TEX / 'oak_ply.jpg')
    floor_m = K.material('valve_lb_floor', rough=.74, image=K.TEX / 'epoxy_grey.jpg')
    chrome = K.material('valve_lb_chrome', (.72, .74, .76), .24, .85)
    dark = K.material('valve_lb_dark', (.08, .08, .09), .55)
    slot_rim = K.material('valve_lb_srim', (.46, .48, .50), .35, .65)
    navy = K.material('valve_lb_navy', (.10, .14, .24), .50)
    pages = K.material('valve_lb_pages', (.88, .86, .80), .78)
    teal = K.material('valve_lb_teal', (.10, .58, .56), .45)
    beige = K.material('valve_lb_beige', (.72, .70, .62), .55)
    lamp = K.material('valve_lb_lamp', (1., .98, .95), .5, emit=9.)

    cx0, cx1, cy0, cy1 = -.75, 1.35, .0, .68
    dx0, dx1, dz0, dz1 = -.22, .20, min(-.162, drw_bot - .004), -.036
    parts = [
        # Countertop slab (recessed outlet slots drawn flush/sunken as dark boxes on surface so loose items never fall in)
        K.box('counter', (cx0, cy0, -.034), (cx1, cy1, .0), ctr_w, .002, 1),
        # Two dark recessed outlet slots (visual rim + dark center plate at z=+0.0004)
        K.box('slot1_rim', (.39, .15, -.001), (.52, .40, .0012), slot_rim),
        K.box('slot1_in', (.402, .162, -.0005), (.508, .388, .0018), dark),
        K.box('slot2_rim', (.88, .15, -.001), (1.01, .40, .0012), slot_rim),
        K.box('slot2_in', (.892, .162, -.0005), (.998, .388, .0018), dark),
        # Lower white cabinet bays (open bay for wooden drawer x in [dx0, dx1], z in [dz0, dz1])
        K.box('cab_left', (cx0, cy0 + .004, ground + .08), (dx0 - .002, cy1, -.0342), white, .001, 1),
        K.box('cab_below', (dx0, cy0 + .004, ground + .08), (dx1, cy1, dz0 - .002), white, .001, 1),
        K.box('cab_right', (dx1 + .002, cy0 + .004, ground + .08), (cx1, cy1, -.0342), white, .001, 1),
        K.box('drw_bay_back', (dx0, .46, dz0), (dx1, cy1, -.0342), white),
        K.box('plinth', (cx0, cy0 + .06, ground + .001), (cx1, cy1, ground + .08), dark),
        # Cabinet handles to the right of the drawer
        K.box('h_cab1', (.58, cy0 - .022, -.28), (.590, cy0 + .004, -.14), chrome, .002, 1),
        K.box('h_cab2', (.65, cy0 - .022, -.28), (.660, cy0 + .004, -.14), chrome, .002, 1),
        # Room walls, floor, ceiling, lights
        K.box('wall_back', (-1.5, cy1 + .002, ground), (2.0, cy1 + .12, 1.95), wall),
        K.box('wall_left', (-1.5, -2.0, ground), (-1.38, cy1 + .12, 1.95), wall),
        K.box('wall_right', (1.88, -2.0, ground), (2.0, cy1 + .12, 1.95), wall),
        K.box('wall_behind', (-1.5, -2.12, ground), (2.0, -2.00, 1.95), wall),
        K.slab('floor', (-1.5, -2.12, ground - .08), (2.0, cy1 + .12, ground), floor_m, .9, 0),
        K.box('ceiling', (-1.5, -2.12, 1.95), (2.0, cy1 + .12, 2.03), white),
        K.box('light_0', (-.6, -.9, 1.93), (.2, -.2, 1.949), lamp, .004, 1),
        K.box('light_1', (.4, -.9, 1.93), (1.2, -.2, 1.949), lamp, .004, 1),
    ]
    if book:
        # Digital Logic textbook on counter at x in [+0.02, +0.20], y in [+0.14, +0.39], height 36 mm
        parts += [
            K.box('book_pages', (.022, .142, .002), (.198, .388, .034), pages),
            K.box('book_top', (.018, .138, .0342), (.202, .392, .037), navy),
            K.box('book_bot', (.018, .138, .0002), (.202, .392, .0022), navy),
            K.box('book_spine', (.018, .138, .0022), (.023, .392, .0342), navy),
        ]
    if teal_box:
        # Small teal/white square box left of book at x in [-0.10, -0.01], y in [+0.06, +0.15]
        parts += [
            K.box('teal_bot', (-.10, .06, .0002), (-.01, .15, .032), teal),
            K.box('teal_top', (-.10, .06, .0322), (-.01, .15, .060), white),
        ]
    if stapler:
        parts.append(K.move(K.box('stapler', (-.065, -.018, .0002), (.065, .018, .042), beige, .003, 1), (-.06, .34, 0.), (0, 0, -25)))
    K.cut_up(parts)

    # Sliding wooden drawer with white front face (axis=[0, -1, 0], q=0 closed at y=-0.012, q>0 pulled out toward -y)
    dy_f = -.012
    d_front = K.box('lb_drw_front', (dx0 + .002, dy_f, dz0 + .002), (dx1 - .002, dy_f + .018, dz1 - .002), white, .001, 1)
    d_hndl = _bar_handle('lb_drw_handle', -.06, .06, dy_f, dz0 + .062, chrome, stand=.024)
    # Wooden box behind front face: floor top at z = -0.148 (matches pen pick z=-0.143 & box pick z=-0.132!)
    bx0, bx1, by0, by1 = dx0 + .018, dx1 - .018, dy_f + .0182, dy_f + .44
    bz0, bz1 = float(drw_bot), -.058
    d_bot = K.box_uv(K.box('lb_drw_bot', (bx0, by0, bz0), (bx1, by1, bz0 + .010), wood_in), .5)
    d_wl = K.box_uv(K.box('lb_drw_wl', (bx0, by0, bz0 + .0102), (bx0 + .012, by1, bz1), wood_in), .5)
    d_wr = K.box_uv(K.box('lb_drw_wr', (bx1 - .012, by0, bz0 + .0102), (bx1, by1, bz1), wood_in), .5)
    d_wb = K.box_uv(K.box('lb_drw_wb', (bx0 + .0122, by1 - .012, bz0 + .0102), (bx1 - .0122, by1, bz1), wood_in), .5)
    drawer = d_front
    for p in (d_hndl, d_bot, d_wl, d_wr, d_wb):
        drawer = K.join(drawer, p)
    drawer.name = 'drawer'

    joints = {'drawer': dict(joint='slide', axis=[0., -1., 0.], limits=[0., .35], q0=float(drawer_open))}
    return parts + [drawer], joints


@K.model
def red_pen():
    """Metallic dark-red ballpoint pen (~126 mm long along +x, 12.6 mm gripped diameter matching 12.6-15.0 mm
    measured DROID jaw width; flat bottom so it rests steadily in the drawer). Origin at grip center, z = 0 on surface."""
    red = K.material('valve_pen_red', (.52, .05, .04), .24, .55)
    silver = K.material('valve_pen_silver', (.76, .78, .80), .18, .90)
    barrel = _grid_box('pen_barrel', (-.048, -.0063, 0.), (.048, .0063, .013), red, step=.006)
    tip = K.box('pen_tip', (.0482, -.0040, .0025), (.063, .0040, .0105), silver)
    cap = K.box('pen_cap', (-.062, -.0050, .0015), (-.0482, .0050, .0115), silver)
    clip = K.box('pen_clip', (-.045, .0063, .004), (-.008, .0076, .009), silver)
    ob = barrel
    for p in (tip, cap, clip):
        ob = K.join(ob, p)
    ob.name = 'pen'
    return [ob]


@K.model
def staples_box():
    """Black Bostitch staples box (~105 mm long along +x, 37.6 mm gripped width along y matching 37.9 mm measured DROID gap,
    24 mm tall). Grid-subdivided sides so jaws never sink in."""
    black = K.material('valve_st_black', (.05, .05, .06), .48)
    white = K.material('valve_st_white', (.84, .84, .82), .55)
    body = _grid_box('st_body', (-.052, -.0188, 0.), (.052, .0188, .024), black, step=.006)
    band = K.box('st_band', (-.040, -.0180, .024), (.040, .0180, .0246), white)
    ob = K.join(body, band)
    ob.name = 'staples_box'
    return [ob]



