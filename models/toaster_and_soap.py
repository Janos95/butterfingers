"""(WEIRD long tables, office kitchen counter, hallway drawer counter, window counter)."""
from math import cos, pi, radians, sin

from models import kit as K
from models.kit import model


def _rrect(x0, x1, y0, y1, r, n=5):
    pts = []
    for cx, cy, a0 in ((x1 - r, y0 + r, -pi / 2), (x1 - r, y1 - r, 0.), (x0 + r, y1 - r, pi / 2), (x0 + r, y0 + r, pi)):
        for k in range(n + 1):
            a = a0 + (pi / 2) * k / n
            pts.append((cx + r * cos(a), cy + r * sin(a)))
    return pts


def _loft_tube(name, frames, mat, n=24):
    """Loft a closed circular tube from [(cx, cy, cz, tx, ty, tz, r), ...] with explicit tangent and radius."""
    from mathutils import Vector
    loops = []
    for cx, cy, cz, tx, ty, tz, r in frames:
        t = Vector((tx, ty, tz)).normalized()
        ref = Vector((0., 1., 0.)) if abs(t.y) < .9 else Vector((1., 0., 0.))
        u = (ref - t * ref.dot(t)).normalized()
        v = t.cross(u)
        c = Vector((cx, cy, cz))
        loops.append([tuple(c + u * (r * cos(2 * pi * k / n)) + v * (r * sin(2 * pi * k / n))) for k in range(n)])
    return K.loft(name, loops, mat)


@model
def kitchen_sink(y0=-1.60, y1=1.60, ground=-.88, with_coffee=True):
    """WEIRD office kitchen counter with dark charcoal stone top, drop-in stainless steel sink, blue-grey tile backsplash,
    honey-oak lower and upper cabinets, coffee airpots on left, and swiveling pull-out kitchen faucet (`spout`).
    Origin (0, 0, 0) at faucet pedestal base on the countertop/sink deck; -x into the room (toward robot), +y left along counter."""
    stone = K.material('sponge_stone', (.22, .23, .24), .30)
    steel = K.material('sponge_steel', (.58, .60, .62), .22, .88)
    chrome = K.material('sponge_chrome', (.72, .74, .76), .12, .95)
    oak = K.material('sponge_oak', (.54, .35, .17), .42)
    tile = K.material('sponge_tile', (.23, .26, .30), .45)
    wall = K.material('sponge_wall', (.78, .78, .76), .85)
    floor_m = K.material('sponge_floor', (.32, .33, .35), .75)
    dark = K.material('sponge_dark', (.10, .10, .11), .40)
    wood_ch = K.material('sponge_chopstick', (.70, .54, .32), .55)
    label = K.material('sponge_label', (.90, .90, .88), .65)

    # Countertop slab with cutout for recessed sink basin: x in [-0.389, -0.114], y in [-0.191, +0.203]
    sx0, sx1, sy0, sy1, sr = -.389, -.114, -.191, .203, .026
    top = K.extrude('counter_top', [(-.468, y0), (.130, y0), (.130, y1), (-.468, y1)], -.038, 0., stone, .003, 2)
    K.cut(top, K.extrude('sink_cut', _rrect(sx0, sx1, sy0, sy1, sr), -.06, .06, stone))

    # Drop-in stainless steel flange around sink + recessed basin walls & floor (depth 0.136 m)
    flange = K.extrude('sink_flange', _rrect(-.436, .048, -.234, .254, .018), .0002, .0045, steel, .0015, 1)
    K.cut(flange, K.extrude('flange_cut', _rrect(sx0, sx1, sy0, sy1, sr), -.02, .02, steel))
    sd, wt = -.136, .006
    basin = K.extrude('sink_basin', _rrect(sx0 - wt, sx1 + wt, sy0 - wt, sy1 + wt, sr + wt), sd - wt, .0002, steel)
    K.cut(basin, K.extrude('basin_in', _rrect(sx0, sx1, sy0, sy1, sr), sd, .03, steel))
    drain = K.move(K.revolve('drain', [(0, 0), (.042, 0), (.042, .003), (.014, .003), (0, .004)], dark, 24),
                   (-.225, .000, sd + .0003))
    parts = [top, flange, basin, drain]

    # Decorative chopsticks lying on sink basin floor
    for i, dy in enumerate((-.008, .008)):
        parts.append(K.move(K.box(f'chop_{i}', (-.11, -.003, 0.), (.11, .003, .005), wood_ch),
                            (-.23, -.01 + dy, sd + .001), (0., 0., -22. + 4. * i)))

    # Fixed sink deck fixtures: chrome air-gap cylinder & small water filter faucet (right of main faucet)
    parts.append(K.move(K.revolve('airgap', [(0, .0045), (.020, .0045), (.020, .048), (.017, .051), (0, .051)], chrome, 20),
                        (-.076, -.127, 0.)))
    parts.append(K.move(K.revolve('filter_base', [(0, .0045), (.015, .0045), (.014, .042), (0, .042)], chrome, 16),
                        (-.062, -.218, 0.)))

    # Lower honey-oak cabinet (hollowed under sink), doors, stainless dishwasher on right
    cab = K.box('lower_cab', (-.452, y0, ground + .001), (.128, y1, -.0385), oak, .002, 1)
    K.cut(cab, K.box('cab_cut', (sx0 - .025, sy0 - .025, sd - .025), (sx1 + .025, sy1 + .025, .02), oak))
    parts.append(cab)
    for i, (ya, yb) in enumerate(((-.56, -.02), (.00, .54), (.56, 1.10))):
        parts.append(K.box(f'door_{i}', (-.464, ya, ground + .09), (-.4525, yb, -.055), oak, .002, 1))
    parts.append(K.box('dishwasher', (-.468, -1.24, ground + .06), (-.4525, -.62, -.050), steel, .003, 1))
    parts.append(K.box('dw_handle', (-.495, -1.16, -.125), (-.468, -.70, -.100), chrome, .003, 1))

    # Backsplash (dark blue-grey tile), honey-oak upper cabinets, walls, floor, ceiling, lights
    parts += [
        K.box('backsplash', (.125, y0, .0002), (.155, y1, .475), tile),
        K.box('up_cab', (-.170, y0, .472), (.128, .75, 1.18), oak, .003, 1),
        K.box('up_sign', (-.173, .38, .50), (-.1705, .64, .65), label),
        K.box('wall_back', (.155, y0 - .4, ground), (.21, y1 + .6, 1.45), wall),
        K.box('wall_r', (-2.20, y0 - .4, ground), (.21, y0 - .32, 1.45), wall),
        K.box('wall_l', (-2.20, y1 + .52, ground), (.21, y1 + .60, 1.45), wall),
        K.box('wall_front', (-2.20, y0 - .4, ground), (-2.12, y1 + .6, 1.45), wall),
        K.box('floor', (-2.20, y0 - .4, ground - .05), (.21, y1 + .6, ground), floor_m),
        K.box('ceiling', (-2.20, y0 - .4, 1.45), (.21, y1 + .6, 1.50), wall),
    ]
    lamp = K.material('sponge_lamp', (1., .97, .92), .5, emit=14.)
    for i, (lo, hi) in enumerate((
        ((-.75, -.75, 1.41), (-.25, -.25, 1.448)),
        ((-.75, .15, 1.41), (-.25, .65, 1.448)),
        ((-1.55, -.25, 1.41), (-1.05, .25, 1.448)),
    )):
        parts.append(K.box(f'lamp_{i}', lo, hi, lamp))

    # Coffee airpots & carafe on left of counter (y > +0.32)
    if with_coffee:
        parts.append(K.box('airpot_tray', (-.36, .48, .0005), (-.04, 1.24, .048), dark, .003, 1))
        for i, yc in enumerate((.60, .85, 1.10)):
            parts.append(K.move(K.revolve(f'airpot_{i}', [
                (0, .048), (.072, .048), (.074, .295), (.068, .305), (0, .305)
            ], steel, 20), (-.14, yc, 0.)))
            parts.append(K.move(K.revolve(f'airpot_cap_{i}', [
                (0, .305), (.070, .305), (.065, .365), (.045, .375), (0, .375)
            ], dark, 20), (-.14, yc, 0.)))
        parts.append(K.move(K.revolve('carafe', [
            (0, .0005), (.058, .0005), (.062, .02), (.054, .185), (.048, .195), (0, .195)
        ], steel, 20), (-.23, .34, 0.)))

    # Fixed faucet pedestal base ring on sink deck (z = 0.0045..0.039)
    parts.append(K.revolve('faucet_base', [
        (0, .0045), (.027, .0045), (.026, .016), (.024, .039), (0, .039)
    ], chrome, 24))

    # Hinged pull-out faucet upper body + angled spout + bulbous sprayer head
    # Local origin at (0, 0, 0.041) -> 2 mm clearance above fixed base; points along -x at q=0.
    # Axis [0, 0, -1]: positive q swivels from -x toward +y (LEFT across sink).
    collar = K.revolve('spout', [
        (0, 0.), (.0235, 0.), (.023, .062), (.021, .078), (.014, .086), (0, .086)
    ], chrome, 24)
    # Angled tapered neck + bulbous sprayer head (dense ~4 mm rings for accurate finger contact)
    # In local coords (z_world = z_local + 0.036 + 0.041 = z_local + 0.077):
    # Start sprayer center at world (-0.200, 0, 0.186) -> local (-0.200, 0, 0.109), nozzle bottom (-0.208, 0, 0.080)
    neck_frames = [
        (-.012, 0., .018, -.82, 0., .57, .0145),
        (-.040, 0., .038, -.82, 0., .57, .0148),
        (-.070, 0., .059, -.82, 0., .57, .0152),
        (-.100, 0., .080, -.82, 0., .57, .0158),
        (-.130, 0., .100, -.84, 0., .54, .0168),
        (-.155, 0., .114, -.90, 0., .42, .0195),
        (-.172, 0., .119, -.98, 0., .18, .0235),
        (-.188, 0., .119, -.96, 0., -.26, .0260),
        (-.200, 0., .111, -.74, 0., -.67, .0262),
        (-.207, 0., .098, -.42, 0., -.91, .0248),
        (-.211, 0., .084, -.24, 0., -.97, .0220),
        (-.212, 0., .077, -.20, 0., -.98, .0160),
    ]
    neck = _loft_tube('spout_neck', neck_frames, chrome, n=28)
    # Top loop handle on faucet body (clear of hand path)
    handle = K.sweep('spout_handle', [
        (0., 0., .082), (-.018, 0., .106), (-.045, 0., .116), (-.062, 0., .112)
    ], K.circle(.007, 12), chrome, up=(0, 1, 0))
    spout = K.join(K.join(collar, neck), handle)
    spout.location = (0., 0., .041)
    parts.append(spout)

    joints = dict(spout=dict(joint='hinge', axis=[0., 0., -1.], limits=[-1.15, 1.15], q0=0.))
    return parts, joints


@model
def toaster(with_knob=False):
    """Brushed stainless 4-slice toaster matching WEIRD office kitchen (width 0.250 x depth 0.255 x height 0.195 m).
    Origin at front-bottom center, front control panel at x=0 facing -x, body extends to +x."""
    steel = K.material('wt_steel', (.62, .64, .66), .20, .92)
    dark = K.material('wt_dark', (.10, .10, .11), .40)
    chrome = K.material('wt_chrome', (.76, .78, .80), .12, .96)
    hx, hy, h = .250, .126, .195
    body = K.box('toaster_body', (0., -hy, .008), (hx, hy, h), steel, .016, 3)
    base = K.box('toaster_base', (.008, -hy + .008, 0.), (hx - .008, hy - .008, .012), dark, .003, 1)
    parts = [K.join(body, base)]
    # 4 dark bread slots on top (recessed visual bars)
    for sy in (-.082, -.036, .036, .082):
        parts.append(K.box(f'slot_{sy:.3f}', (.042, sy - .011, h - .003), (hx - .042, sy + .011, h + .001), dark))
    # Two lift levers in middle of front panel
    for ly in (-.018, .018):
        parts.append(K.box(f'lever_{ly:.3f}', (-.020, ly - .004, .095), (.002, ly + .004, .112), chrome, .002, 1))
    # Left knob (fixed)
    parts.append(K.move(K.revolve('lknob', [(0, 0), (.017, 0), (.017, .022), (.015, .024), (0, .024)], chrome, 24),
                        (.002, .082, .054), (0., -90., 0.)))
    if not with_knob:
        parts.append(K.move(K.revolve('rknob', [(0, 0), (.017, 0), (.017, .022), (.015, .024), (0, .024)], chrome, 24),
                            (.002, -.082, .054), (0., -90., 0.)))
        return parts
    # Right knob hinged around -x axis (local origin at (-0.002, -0.082, 0.054), diameter 35 mm, 24 mm proud)
    rknob = K.move(K.revolve('knob', [(0, 0), (.0175, 0), (.0175, .024), (.0155, .026), (0, .026)], chrome, 32),
                   (0., 0., 0.), (0., -90., 0.))
    rknob.location = (-.002, -.082, .054)
    parts.append(rknob)
    joints = dict(knob=dict(joint='hinge', axis=[1., 0., 0.], limits=[-2.4, 2.4], q0=0.))
    return parts, joints


@model
def toaster_bowl(r=.074, foot=.044, height=.062, wall=.0035, rgb=(.16, .24, .68), rim_rgb=None):
    """Smooth plastic kitchen bowl with rolled rim (dense mesh for clean rim contact)."""
    mat = K.material(f'wb_{rgb[0]:.2f}_{rgb[1]:.2f}_{rgb[2]:.2f}', rgb, .32)
    prof = [
        (0., 0.), (foot, 0.), (foot + .006, .005),
        (.5 * (foot + r) + .006, .40 * height),
        (r - .004, .82 * height), (r, height - .004), (r - .001, height),
        (r - wall, height), (r - wall - .003, .82 * height),
        (.5 * (foot + r) - wall + .004, .40 * height),
        (foot - wall, .006), (0., .005),
    ]
    ob = K.revolve('bowl', prof, mat, 48)
    if rim_rgb:
        rmat = K.material(f'wbr_{rim_rgb[0]:.2f}_{rim_rgb[1]:.2f}_{rim_rgb[2]:.2f}', rim_rgb, .32)
        K.paint(ob, rmat, lambda c, n: c.z > .65 * height)
    return [ob]


@model
def toaster_soap(r=.034, height=.155, rgb=(.86, .88, .90)):
    """Clear/pale plastic pump soap dispenser bottle."""
    body_m = K.material('ws_body', rgb, .25)
    pump_m = K.material('ws_pump', (.92, .92, .90), .35)
    body = K.revolve('bottle', [
        (0, 0), (r * .9, 0), (r, .012), (r, height * .68), (r * .6, height * .78),
        (.013, height * .82), (.013, height * .92), (0, height * .92)
    ], body_m, 28)
    neck = K.revolve('pump_neck', [
        (0, height * .92), (.010, height * .92), (.010, height), (0, height)
    ], pump_m, 16)
    nozzle = K.box('pump_noz', (-.042, -.006, height - .012), (.008, .006, height), pump_m, .002, 1)
    return [K.join(K.join(body, neck), nozzle)]
