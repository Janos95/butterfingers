"""(glove: kitchen appliances and dressers)."""
from models import kit as K

model = K.model


@model
def induction_hob(lx=.275, ly=.335, h=.052):
    """White portable cassette stove / induction cooker with recessed black burner pan and front knob.
    Origin at center-bottom on tabletop; top grate support at z = h."""
    white = K.material('induction_hob_white', (.92, .92, .91), .32)
    black = K.material('induction_hob_black', (.09, .09, .10), .35)
    body = K.box('hob_body', (-lx / 2, -ly / 2, 0.), (lx / 2, ly / 2, h - .004), white, .008, 2)
    K.cut(body, K.box('burner_well', (-lx * .38, -ly * .28, h - .022), (lx * .38, ly * .36, h + .01), black))
    parts = [
        body,
        # Black burner grate plate where the skillet rests at z = h
        K.box('grate', (-lx * .36, -ly * .26, h - .022), (lx * .36, ly * .34, h), black, .002, 1),
        # Front-left control knob
        K.move(K.revolve('knob', [(0, 0), (.016, 0), (.016, .012), (0, .012)], black, 20),
               (-lx * .28, -ly * .38, h - .004)),
    ]
    return parts


@model
def mint_skillet(lx=.155, ly=.125, h=.040, handle_l=.165, handle_w=.0185, handle_h=.020):
    """Square pale-mint nonstick tamagoyaki skillet with straight light-wood handle extending along +x.
    Origin at center-bottom of skillet body; handle bottom sits at z = 0.002 so it rests near the grate height."""
    mint = K.material('induction_skillet_mint', (.72, .83, .82), .28)
    wood = K.material('induction_skillet_wood', (.80, .70, .55), .52)
    red = K.material('induction_skillet_red', (.72, .18, .18), .35)
    hx, hy = lx / 2, ly / 2
    pan = K.box('pan', (-hx, -hy, 0.), (hx, hy, h), mint, .008, 2)
    K.cut(pan, K.box('pan_in', (-hx + .007, -hy + .007, .006), (hx - .007, hy - .007, h + .02), mint))
    # Short mint neck collar joining pan body to wooden handle
    neck = K.box('neck', (hx - .002, -.014, .008), (hx + .022, .014, .028), mint, .003, 1)
    # Straight wooden handle (width 18.5 mm matching 18.0 mm recorded jaw width, height 20 mm centered at z=0.015)
    handle = K.box('handle', (hx + .020, -handle_w / 2, .005), (hx + .020 + handle_l, handle_w / 2, .005 + handle_h), wood, .0035, 2)
    dot = K.box('temp_dot', (hx + .023, -.006, .005 + handle_h - .001), (hx + .035, .006, .005 + handle_h + .0012), red)
    return [pan, neck, handle, dot]


@model
def white_water_dispenser(q0=0., bottle=True):
    """White upright water dispenser scaled to the 280 mm door width measured from 0086_1179 (0.52 mm RMS circle fit).
    Origin on the floor under the middle of its front; lower door hinged on the left at (-0.135, 0.0147)."""
    from math import cos, pi, sin
    import numpy as np
    from models.doors import _no_children, water_jug
    white, shade = K.material('dispenser', (.86, .885, .885), .22), K.material('dispenser_shade', (.74, .77, .775), .3)
    dark = K.material('dispenser_dark', (.10, .11, .11), .5)
    steel, red = K.material('dispenser_tap', (.72, .75, .75), .25, .5), K.material('dispenser_red', (.78, .08, .07), .35)
    blue = K.material('dispenser_blue', (.20, .48, .70), .35)
    W, D, H, y0 = .143, .345, .820, .0275
    body = K.loft('dispenser', [[(x, y, z) for x, y in K.rounded_rect((-W+e, y0+f), (W-e, D), .016, 6)] for z, e, f in ((.022, 0, 0), (.372, 0, 0))], white)
    head = K.loft('head', [[(x, y, z) for x, y in K.rounded_rect((-W+e, y0+f), (W-e, D-e), .055-e*.3, 8)] for z, e, f in ((.3715, .004, .004),
            (.380, 0, 0), (.770, 0, 0), (.796, .004, .010), (.812, .014, .026), (.820, .030, .048))], white)
    K.join(body, head)
    niche = K.loft('niche', [[(-w, y, z0), (w, y, z0), (w, y, z1),
                              (-w, y, z1)] for y, w, z0, z1 in ((-.02, .100, .424, .722), (.02, .096, .424, .716),
                              (.125, .080, .424, .690))], shade)
    K.cut(body, K.bevel(niche, .010, 3))
    K.cut(body, K.box('cupboard', (-.116, 0, .058), (.116, D-.03, .350), shade, .006, 2))
    K.cut(body, K.move(K.revolve('socket', [(0, 0), (.036, 0), (.046, .040), (.046, .2), (0, .2)], shade, 40), (0, .180, .740)))
    parts = [body]
    rim = [(.092*cos(a), .080-.080*sin(a)*1.02) for a in np.linspace(pi, 0, 33)]
    tray = K.extrude('drip_tray', [(x, y) for x, y in rim][::-1], .4245, .4325, white, .002, 2)
    for i in range(6):
        y = .012+.0115*i
        w = .092*max(.05, 1-((.080-y)/.0816)**2)**.5-.010
        K.cut(tray, K.box('slot', (-w, y, .4275), (w, y+.0055, .44), dark))
    parts.append(tray)
    for i, (x, col) in enumerate(((-.038, red), (.038, blue))):
        tap = K.revolve(f'tap_{i}', [(0, .588), (.0085, .588), (.0100, .592), (.0100, .640), (.0125, .642), (.0125, .660), (0, .662)], steel, 24)
        K.move(tap, (x, .062, 0))
        K.join(tap, K.move(K.revolve('arm', [(0, 0), (.0095, 0), (.0095, .066), (0, .066)], steel, 20), (x, .062, .628), (-90, 0, 0)))
        parts.append(tap)
        parts.append(K.box(f'tap_lever_{i}', (x-.0095, .028, .6625), (x+.0095, .078, .6705), col, .003, 2))
    parts.append(K.box('tap_plate', (-.062, .1130, .585), (.062, .1185, .600), shade, .001, 1))
    sticker = K.material('dispenser_sticker', rough=.45, image=_no_children(K.TEX/'dispenser_sticker.png'))
    parts.append(K.fit_uv(K.box('sticker', (-.044, .1105, .470), (-.016, .1125, .528), sticker, .0002, 1), (-.044, .470), (-.016, .528), (0, 2)))
    for x in (-W+.045, W-.045):
        for y in (.09, D-.05):
            parts.append(K.move(K.revolve(f'dispenser_foot_{x:.1f}{y:.1f}', [(0, 0), (.016, 0), (.018, .003), (.018, .0218), (0, .0218)], dark, 20),
                                (x, y, 0)))
    if bottle:
        jug = water_jug(r=.120, height=.350, red=(.70, .10, .16))[0]
        parts.append(K.move(jug, (0, .180, .752+.350+.044), (180, 0, 0)))
    hx, hy, w = -.1350, .0147, .2795
    outline = [(-.0085, -hy+.010), (-.0055, -hy+.0030),
               (.0015, -hy)]+[(w-.012+.012*sin(a), -hy+.012-.012*cos(a)) for a in np.linspace(0, pi/2, 8)]+[(w, .0268-hy-.002),
               (w-.002, .0268-hy), (-.0065, .0268-hy), (-.0085, .0248-hy)]
    door = K.extrude('door', outline, .046, .366, white, .003, 3)
    K.cut(door, K.box('back', (.016, .0060-hy, .064), (w-.022, .04, .348), shade, .003, 2))
    return parts+[door], {'door': K.hinged(door, (hx, hy, 0), (0., 1.9), q0, (0., 0., -1.))}


@model
def induction_loft(**kw):
    """Same loft room as models's loft, with large angled walls/floor split by cut_up so BVH/edge lists never overflow."""
    return K.cut_up(K.MODELS['loft'](**kw))
