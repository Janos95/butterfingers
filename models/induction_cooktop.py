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
    from models.doors import water_dispenser_body
    return water_dispenser_body(q0, bottle, W=.143, head_y0=.0275, head_r=.055, head_f0=.004,
                                niche_w=(.100, .096, .080), cup_w=.116, rim_w=.092, tap_x=.038,
                                plate_w=.062, stick_x=(-.044, -.016), foot_in=.045, hx=-.1350, door_w=.2795)


@model
def induction_loft(**kw):
    """Same loft room as models's loft, with large angled walls/floor split by cut_up so BVH/edge lists never overflow."""
    return K.cut_up(K.MODELS['loft'](**kw))
