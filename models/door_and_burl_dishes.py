"""(DROID TRI modern rooms)."""
from math import cos, pi, sin
from pathlib import Path

import numpy as np

from models import kit as K, textures as T

TEX = Path(__file__).parent/'tex'
model = K.model


@model
def white_lock_door(blade_t=.0106, blade_h=.036, blade_d=.026, floor_z=-1.03):
    """White panelled room door in a purple-walled hallway with a rotating brass deadbolt thumbturn (`lock`).
    Origin at the deadbolt thumbturn center (0, 0, 0), door face at y = +0.032, room toward -y, right wall toward +x.
    `lock` hinges about [0, -1, 0] (positive = anticlockwise looking at the door from the room)."""
    from models.furniture import _dense
    white = K.material('burl_door_white', (.91, .91, .90), .42)
    purple = K.material('burl_wall_purple', (.17, .12, .34), .68)
    wood = K.material('burl_floor_oak', rough=.46, image=T.planks(TEX/'burl_oak.png', 16))
    brass = K.material('burl_ant_brass', (.46, .39, .26), .28, .85)
    dark = K.material('burl_trim_dark', (.14, .14, .16), .5)

    # Door slab (x: -0.74 to +0.06, y: 0.032 to 0.074, z: floor_z to floor_z+2.08)
    z0, z1 = floor_z, floor_z+2.08
    door = K.box('door', (-.74, .032, z0+.005), (.06, .074, z1), white, .002, 2)
    # Recessed shaker panels (visual depth matching white 2-panel/6-panel door)
    for (x0, x1, za, zb) in ((-.62, -.38, z0+.18, -.08), (-.30, -.06, z0+.18, -.08),
                             (-.62, -.38, .08, .92), (-.30, -.06, .08, .92)):
        K.cut(door, K.box('pan', (x0, .020, za), (x1, .042, zb), white))
    # Door casing trim and jambs
    jamb_r = K.box('jamb_r', (.062, .016, z0), (.155, .074, z1+.08), white, .002, 2)
    jamb_l = K.box('jamb_l', (-.835, .016, z0), (-.742, .074, z1+.08), white, .002, 2)
    jamb_t = K.box('jamb_t', (-.835, .016, z1+.002), (.155, .074, z1+.085), white, .002, 2)
    # Purple wall flanking the door + double white light switch on the right
    wall_r = K.box('wall_r', (.155, .030, z0), (1.85, .12, z1+.65), purple)
    wall_l = K.box('wall_l', (-2.1, .030, z0), (-.835, .12, z1+.65), purple)
    wall_t = K.box('wall_t', (-.835, .030, z1+.085), (.155, .12, z1+.65), purple)
    base_r = K.box('base_r', (.155, .018, z0), (1.85, .032, z0+.12), white)
    sw_plate = K.box('sw_plate', (.26, .022, .06), (.38, .032, .18), white, .002, 2)
    sw_r1 = K.box('sw_r1', (.285, .014, .09), (.315, .024, .15), white, .001, 2)
    sw_r2 = K.box('sw_r2', (.325, .014, .09), (.355, .024, .15), white, .001, 2)
    # Floor and back/side walls so cameras see a closed room
    floor = K.box('floor', (-2.1, -2.5, z0-.05), (1.85, .15, z0), wood)
    wall_s = K.box('wall_side', (-2.1, -2.5, z0), (-1.95, .05, z1+.65), purple)
    wall_b = K.box('wall_back', (-2.1, -2.5, z0), (1.85, -2.4, z1+.65), purple)
    # Static brass doorknob 136 mm below deadbolt
    knob_p = [(0, 0), (.033, 0), (.033, .008), (.020, .014), (.012, .018), (.012, .032),
              (.028, .042), (.030, .056), (.022, .066), (0, .068)]
    knob = K.move(K.revolve('knob', knob_p, brass, 36), (0, .032, -.136), (90, 0, 0))
    # Static brass deadbolt escutcheon plate on door face (y = +0.016..+0.032)
    escut = K.move(K.revolve('escut', [(0, 0), (.032, 0), (.032, .010), (.028, .016), (0, .016)], brass, 40),
                   (0, .032, 0), (90, 0, 0))

    # Moving brass deadbolt thumbturn (`lock`): vertical ridge at q=0, pinched across x (width = blade_t)
    # Protrudes blade_d toward -y so fingertips turn it ~87 deg and slip cleanly off the front tip during 6.8-7.4 s
    y_back, y_front = .015, .015 - blade_d
    hub = K.move(K.revolve('lock', [(0, 0), (.014, 0), (.013, .009), (0, .009)], brass, 32),
                 (0, y_back, 0), (90, 0, 0))
    zb0, zb1 = -blade_h/2, blade_h/2
    blade = K.box('blade', (-blade_t/2, y_front, zb0), (blade_t/2, y_back-.001, zb1), brass, .0016, 2)
    _dense(blade, (-blade_t/2, y_front, zb0), (blade_t/2, y_back-.001, zb1), .005)
    lock = K.join(hub, blade)

    from models.lab_tableware import cut_up
    big = cut_up([wall_r, wall_l, wall_t, floor, wall_s, wall_b])
    parts = [door, jamb_r, jamb_l, jamb_t, base_r,
             sw_plate, sw_r1, sw_r2, knob, escut, *big, lock]
    return parts, {'lock': dict(joint='hinge', axis=[0., -1., 0.], limits=[float(np.radians(-15.)), float(np.radians(105.))], q0=0.)}


@model
def concrete_table(depth=.42, length=1.19, height=.74):
    """Modern grey concrete waterfall console table, top at z = 0, origin in middle of top (x=depth, y=length)."""
    conc = K.material('burl_concrete', (.48, .48, .47), .62)
    dark = K.material('burl_dark_trim', (.14, .14, .15), .38, .5)
    a, b = depth/2, length/2
    top = K.box('table_top', (-a, -b, -.045), (a, b, 0), conc, .002, 2)
    leg_l = K.box('leg_l', (-a, b-.048, -height), (a, b, -.045), conc, .002, 2)
    leg_r = K.box('leg_r', (-a, -b, -height), (a, -b+.048, -.045), conc, .002, 2)
    # Inset black rectangular pull on the right concrete slab
    pull = K.box('pull', (-.035, -b-.006, -.52), (.035, -b+.002, -.22), dark, .002, 2)
    return [top, leg_l, leg_r, pull]


@model
def silver_bowl(r_top=.0941, r_foot=.048, height=.064, wall=.0032):
    """Brushed stainless-steel round bowl, resting on z = 0, origin at base center."""
    steel = K.material('burl_steel', (.76, .77, .78), .22, .92)
    prof = [
        (0, 0), (r_foot, 0), (r_foot+.014, .008), (r_top*.76, .024), (r_top*.93, .044), (r_top, height),
        (r_top-wall, height), (r_top*.93-wall, .044), (r_top*.76-wall, .024), (r_foot+.010, .011),
        (r_foot-.004, wall+.002), (0, wall+.002),
    ]
    return [K.revolve('silver_bowl', prof, steel, 64)]


@model
def burl_plate(r=.142, thick=.012, rim=.018):
    """Rustic warm-brown wood burl charger plate under the silver bowl, flat inner bed at z = `thick`."""
    burl = K.material('burl_burl_wood', (.34, .21, .11), .48)
    n = 48
    t = np.linspace(0, 2*pi, n, endpoint=False)
    # Gentle organic burl lobes around perimeter
    rad = lambda scale, z: [(float(r*scale*(1+.06*sin(5*a)+.04*cos(3*a+1))*cos(a)),
                             float(r*scale*(1+.06*sin(5*a)+.04*cos(3*a+1))*sin(a)), z) for a in t]
    # Build solid stepped disc with recessed flat center bed (r*0.72) at z = thick
    bed = K.revolve('burl_plate', [(0, 0), (r*.72, 0), (r*.94, .003), (r, rim),
                                       (r*.94, rim), (r*.76, thick), (0, thick)], burl, 48)
    return [bed]


@model
def burl_bowl(r=.168, height=.018, base_h=.0095):
    """Low carved rustic warm-brown wood burl dish with matching matte wood rest holding a tilted calculator.
    Origin at bottom center on z = 0; cradle faces -x (calc leans back toward +x, low edge toward -x)."""
    burl = K.material('burl_burl_wood', (.34, .21, .11), .52)
    rest = K.material('burl_burl_rest', (.24, .15, .09), .72)
    # Low carved burl dish profile: wide flat inner bed up to r*0.92, gentle raised rim at `height`
    prof = [(0, 0), (r*.84, 0), (r*.97, .005), (r, height), (r*.95, height),
            (r*.93, base_h+.002), (r*.86, base_h), (0, base_h)]
    bowl = K.revolve('burl_bowl', prof, burl, 48)
    # Low matte burl lip & slim rear rest (blends into wooden dish; completely clear of Franka palm at y < -0.04)
    lip = K.box('cradle_lip', (-.124, -.045, base_h-.001), (-.1175, .045, .016), rest, .0012, 2)
    back = K.box('cradle_back', (-.070, -.032, base_h-.001), (-.035, .038, .052), rest, .004, 2)
    return [K.join(K.join(bowl, lip), back)]


@model
def calc(width=.096, length=.146, thick=.0106, rise=0., overhang=.024):
    """Silver-grey desk calculator with UV-mapped keypad buttons and olive LCD display, key end toward -y, display toward +y.
    Origin at center of underside on z = 0."""
    from models.office import _keypad
    from models.furniture import _dense
    silver = K.material('burl_calc_silver', (.64, .65, .67), .30, .55)
    dark = K.material('burl_calc_dark', (.08, .08, .09), .42)
    lcd = K.material('burl_calc_lcd', (.36, .40, .33), .16)
    keys = K.material('burl_calc_keys', rough=.42, image=_keypad(TEX/'calc_keys.png', 134, 106))

    w, l = width/2, length/2
    split = l - .042
    if rise <= 0.:
        # Silver chassis (slightly recessed by 0.4 mm under keypad/LCD so total thickness stays exact `thick`)
        ob = K.box('calc', (-w, -l, 0), (w, l, thick-.0004), silver, .0016, 2)
        _dense(ob, (-w, -l, 0), (w, l, thick-.0004), .005)
        # UV-mapped keypad plate (0-9, +, -, x, /, AC, CE buttons crisp at 256x256!)
        pad = K.fit_uv(K.box('keypad', (-w+.006, -l+.007, thick-.0012), (w-.006, split-.004, thick), keys),
                       (-w+.006, -l+.007), (w-.006, split-.004))
        # Dark LCD bezel + lighter olive-grey LCD screen window
        bezel = K.box('bezel', (-w+.006, split+.002, thick-.0012), (w-.006, l-.007, thick-.0001), dark, .0004, 1)
        screen = K.box('lcd', (-w+.011, split+.007, thick-.0010), (w-.011, l-.012, thick+.0001), lcd)
        ob = K.join(K.join(K.join(ob, pad), bezel), screen)
        return [ob]
    # Raised overhanging display variant
    body = K.box('calc', (-w, -l, 0), (w, split, thick), silver, .0016, 2)
    nose_l = .044
    nose = K.box('nose', (-w, -.002, 0), (w, nose_l, thick), silver, .0016, 2)
    nose = K.move(nose, (0, split, 0), (rise, 0, 0))
    foot = K.box('foot', (-w+.008, split-.004, 0), (w-.008, l-overhang, .006), dark, .001, 1)
    ob = K.join(K.join(body, nose), foot)
    pad = K.fit_uv(K.box('keypad', (-w+.006, -l+.007, thick-.0010), (w-.006, split-.004, thick+.0003), keys),
                   (-w+.006, -l+.007), (w-.006, split-.004))
    disp = K.move(K.box('disp', (-w+.010, .006, thick-.001), (w-.010, nose_l-.008, thick+.0008), lcd),
                  (0, split, 0), (rise, 0, 0))
    ob = K.join(K.join(ob, pad), disp)
    _dense(ob, (-w, -l, 0), (w, l, thick+.015), .005)
    return [ob]


@model
def door_blue_marker(r=.0081, length=.118, rgb=(.06, .34, .78)):
    """Bright blue cylindrical dry-erase marker, standing upright along +z with flat base at z = 0.
    Dense 5 mm rings along the entire barrel for clean jaw contact."""
    blue = K.material('burl_marker_col', rgb, .30)
    # Crisp flat base at z=0 (r=0.0081 -> 16.2 mm wide flat end so it stands stably by itself!)
    prof = [(0, 0), (r-.0002, 0), (r, .0003)]
    for z in np.linspace(.005, length-.026, 18):
        prof.append((r, float(z)))
    # Slight cap step near top
    prof += [(r*.94, length-.024), (r*.94, length-.022), (r*1.01, length-.020)]
    for z in np.linspace(length-.016, length-.002, 4):
        prof.append((r*1.01, float(z)))
    prof += [(r*.88, length), (0, length)]
    return [K.revolve('door_blue_marker', prof, blue, 40)]


@model
def concrete_room(x0=-1.6, x1=1.2, y0=-1.5, y1=2.2, z0=-.74, h=2.4):
    """Purple-walled modern room with oak plank floor and bright side window for calc_in_bowl."""
    from models.lab_tableware import cut_up
    purple = K.material('burl_room_purple', (.17, .12, .34), .68)
    white = K.material('burl_room_white', (.92, .92, .91), .55)
    wood = K.material('burl_room_oak', rough=.46, image=T.planks(TEX/'burl_oak.png', 16))
    lamp = K.material('burl_room_lamp', (1., .98, .94), .5, emit=16.)
    day = K.material('burl_room_day', (.94, .97, 1.), .4, emit=1.4)
    parts = [
        K.box('floor', (x0, y0, z0-.05), (x1, y1, z0), wood),
        K.box('wall_back', (x1-.02, y0, z0), (x1+.06, y1, z0+h), purple),
        K.box('wall_right', (x0, y0-.06, z0), (x1, y0+.02, z0+h), white),
        K.box('window_r', (-.3, y0+.021, z0+.70), (min(.95, x1-.04), y0+.032, z0+2.10), day),
        K.box('wall_left', (x0, y1-.02, z0), (x1, y1+.06, z0+h), purple),
        K.box('wall_front', (x0-.06, y0, z0), (x0+.02, y1, z0+h), white),
        K.box('ceiling', (x0, y0, z0+h), (x1, y1, z0+h+.05), white),
        K.box('baseboard', (x1-.032, y0, z0), (x1-.018, y1, z0+.11), white),
        K.box('lamp_a', (-.75, -.35, z0+h-.03), (min(.75, x1-.06), .45, z0+h), lamp),
        K.box('lamp_b', (-.75, .65, z0+h-.03), (min(.75, x1-.06), 1.35, z0+h), lamp),
    ]
    return cut_up(parts)


@model
def niche_desk(width=.96, depth=.52, height=.74):
    """Built-in butcher-block oak desk inside a cream-walled alcove niche with doorway trim and purple outer wall.
    Origin at desk front-right corner on z = 0, desk extends toward +x (depth into niche) and +y (left along niche)."""
    from models.lab_tableware import cut_up
    oak = K.material('burl_niche_oak', rough=.42, image=T.planks(TEX/'burl_oak.png', 14))
    cream = K.material('burl_niche_cream', (.84, .81, .74), .68)
    white = K.material('burl_niche_white', (.91, .91, .90), .45)
    purple = K.material('burl_niche_purple', (.44, .43, .54), .68)
    floor_m = K.material('burl_niche_floor', (.35, .28, .22), .55)
    lamp = K.material('burl_niche_lamp', (1., .97, .91), .5, emit=14.)

    # Wood desktop (x: 0 to depth, y: 0 to width, z: -0.032 to 0) + white front apron under desktop
    top = K.box('desk_top', (0, 0, -.032), (depth, width, 0), oak, .0016, 2)
    apron = K.box('apron', (.015, 0, -.12), (.045, width, -.032), white)
    # Niche walls: back (x = depth), right (y = 0), left (y = width), plus doorway trim & outer room floor
    checkerboard_back = K.box('checkerboard_back', (depth, -.05, -height), (depth+.08, width+.05, 1.55), cream)
    checkerboard_right = K.box('checkerboard_right', (-.08, -.08, -height), (depth+.08, 0, 1.55), cream)
    checkerboard_left = K.box('checkerboard_left', (-.08, width, -height), (depth+.08, width+.08, 1.55), cream)
    # Outer hallway trim and walls flanking the niche opening, plus enclosing hallway walls so no camera sees void
    trim_r = K.box('trim_r', (-.12, -.16, -height), (-.04, 0, 1.55), white)
    trim_l = K.box('trim_l', (-.12, width, -height), (-.04, width+.16, 1.55), white)
    wall_or = K.box('wall_or', (-.10, -1.6, -height), (-.02, -.16, 1.55), purple)
    wall_ol = K.box('wall_ol', (-.10, width+.16, -height), (-.02, width+1.6, 1.55), purple)
    wall_hx = K.box('wall_hx', (-1.85, -1.65, -height), (-1.75, width+1.65, 1.60), purple)
    wall_hy0 = K.box('wall_hy0', (-1.85, -1.65, -height), (-.02, -1.55, 1.60), purple)
    wall_hy1 = K.box('wall_hy1', (-1.85, width+1.55, -height), (-.02, width+1.65, 1.60), purple)
    floor = K.box('floor', (-1.85, -1.65, -height-.05), (depth+.1, width+1.65, -height), floor_m)
    ceil = K.box('ceiling', (-1.85, -1.65, 1.55), (depth+.1, width+1.65, 1.60), white)
    lamp_a = K.box('lamp_niche', (.05, .10, 1.51), (.45, width-.10, 1.545), lamp)
    lamp_b = K.box('lamp_room', (-1.15, -.85, 1.51), (-.25, width+.55, 1.545), lamp)
    big = cut_up([checkerboard_back, checkerboard_right, checkerboard_left, wall_or, wall_ol, wall_hx, wall_hy0, wall_hy1, floor, ceil])
    return [top, apron, trim_r, trim_l, lamp_a, lamp_b, *big]


@model
def white_door(width=.85, height=2.08, thick=.038, lever_r=.785, lever_t=.021, lever_h=.016, lever_l=.105):
    """White flush interior room door in a grey-purple wall with a brushed-steel horizontal lever handle.
    Origin on the vertical hinge axis at lever height (z = 0), door extends along -y (0 to -width), swings open toward +x.
    `door` hinges about [0, 0, 1]."""
    from models.furniture import _dense
    from models.lab_tableware import cut_up
    white = K.material('burl_rdoor_white', (.92, .92, .91), .38)
    grey = K.material('burl_rdoor_wall', (.43, .42, .49), .68)
    steel = K.material('burl_rdoor_steel', (.68, .69, .70), .24, .90)
    bright = K.material('burl_rdoor_hall', (.96, .96, .95), .65, emit=1.1)
    wood = K.material('burl_rdoor_oak', rough=.46, image=T.planks(TEX/'burl_oak.png', 16))
    lamp = K.material('burl_rdoor_lamp', (1., .98, .94), .5, emit=18.)

    z0, z1 = -.95, -.95+height
    # Static wall & jambs around doorway (y in [-width-0.015, +0.01])
    jamb_h = K.box('jamb_h', (-.055, .005, z0), (.055, .105, z1+.09), white, .002, 2)
    jamb_l = K.box('jamb_l', (-.055, -width-.115, z0), (.055, -width-.015, z1+.09), white, .002, 2)
    jamb_t = K.box('jamb_t', (-.055, -width-.115, z1+.005), (.055, .105, z1+.095), white, .002, 2)
    wall_l = K.box('wall_l', (-.045, .105, z0), (.055, 1.8, z1+.6), grey)
    wall_r = K.box('wall_r', (-.045, -width-1.8, z0), (.055, -width-.115, z1+.6), grey)
    wall_t = K.box('wall_t', (-.045, -width-.115, z1+.095), (.055, .105, z1+.6), grey)
    # Bright hallway enclosure behind doorway (x=0.45..1.65 + hallway ceiling/side walls so door opens >32 deg freely
    # and outside camera always stands on the room side seeing the arm, hand, and lever handle!)
    hall_b = K.box('hall_b', (.45, -2.0, z0), (1.65, 1.8, z1+.6), bright)
    hall_l = K.box('hall_l', (.055, .06, z0), (.50, 1.8, z1+.6), bright)
    hall_r = K.box('hall_r', (.055, -width-1.8, z0), (.50, -width-.06, z1+.6), bright)
    hall_t = K.box('hall_t', (.055, -width-.15, z1+.02), (.50, .15, z1+.60), bright)
    floor = K.box('floor', (-2.0, -2.0, z0-.05), (.55, 1.8, z0), wood)
    ceil = K.box('ceiling', (-2.0, -2.0, z1+.60), (.55, 1.8, z1+.65), white)
    lamp_rm = K.box('lamp_room', (-1.15, -.95, z1+.56), (-.20, .15, z1+.595), lamp)
    lamp_hl = K.box('lamp_hall', (.08, -.80, z1-.01), (.42, .02, z1+.018), lamp)

    # Moving door slab + rosette + brushed-steel horizontal lever handle (ONE closed joined body 'door')
    slab = K.box('door', (-thick/2, -width+.003, z0+.008), (thick/2, -.004, z1-.004), white, .002, 2)
    ros = K.move(K.revolve('ros', [(0, 0), (.027, 0), (.027, .010), (0, .010)], steel, 32),
                 (-thick/2, -lever_r, 0), (0, -90, 0))
    neck = K.move(K.revolve('neck', [(0, 0), (.010, 0), (.010, .038), (0, .038)], steel, 24),
                  (-thick/2-.008, -lever_r, 0), (0, -90, 0))
    # Horizontal brushed-steel lever bar running toward +y from -lever_r to -lever_r + lever_l
    x_bar = -thick/2 - .040
    bar = K.box('bar', (x_bar-lever_t/2, -lever_r-.008, -lever_h/2),
                (x_bar+lever_t/2, -lever_r+lever_l, lever_h/2), steel, .0016, 2)
    _dense(bar, (x_bar-lever_t/2, -lever_r-.008, -lever_h/2),
           (x_bar+lever_t/2, -lever_r+lever_l, lever_h/2), .005)
    door_ob = K.join(K.join(K.join(slab, ros), neck), bar)

    big = cut_up([wall_l, wall_r, wall_t, hall_b, hall_l, hall_r, hall_t, floor, ceil])
    return [jamb_h, jamb_l, jamb_t, lamp_rm, lamp_hl, *big, door_ob], {'door': dict(joint='hinge', axis=[0., 0., 1.], limits=[-5., 95.], q0=0.)}

