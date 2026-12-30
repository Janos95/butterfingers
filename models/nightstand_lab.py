"""The round table and lab in HoloAssist z009, frames around 223–303 s.
The folded instructions, carton, far walls and lamp positions are estimates.
"""
from math import pi, sin, cos

import numpy as np
from PIL import ImageDraw

from models import kit as K
from models.nightstand_finishes import grain, finish, font


def instructions():
    """Draw our own cover and parts key. Project each sheet-metal piece in turn."""
    page = grain((700, 990), (216, 213, 201), 2, 196, 1)
    ink, paper = '#20201f', '#f6f4eb'
    d = ImageDraw.Draw(page)
    d.text((46, 42), 'KNARREVIK', font=font(65), fill=ink)
    d.line((48, 138, 652, 138), ink, 3)

    def project(x, y, z):
        return 350+.91*x-.62*y, 700+.34*x+.29*y-.926*z

    def panel(corners, fill=paper):
        pts = [project(*p) for p in corners]
        d.polygon(pts, fill)
        d.line([*pts, pts[0]], ink, 6, joint='curve')

    def leg(x, y):
        a, b = (22 if x < 0 else -22), (22 if y < 0 else -22)
        panel([(x, y, 0), (x+a, y, 0), (x+a, y, 445), (x, y, 445)])
        panel([(x, y, 0), (x, y+b, 0), (x, y+b, 445), (x, y, 445)], '#c9c9c4')
        for h in (176, 222, 433):
            u, v = project(x, y+b/2, h)
            d.ellipse((u-3, v-4, u+3, v+4), ink)

    def shelf(z, lip):
        panel([(-180, 135, z), (180, 135, z), (180, 135, z-lip), (-180, 135, z-lip)])
        panel([(180, -135, z), (180, 135, z), (180, 135, z-lip), (180, -135, z-lip)], '#c9c9c4')
        panel([(-180, -135, z), (180, -135, z), (180, 135, z), (-180, 135, z)])

    leg(-180, -135)
    leg(-180, 135)
    leg(180, -135)
    shelf(205, 35)
    shelf(451, 23)
    leg(180, 135)
    d.rounded_rectangle((48, 855, 652, 948), 16, outline=ink, width=3)
    d.text((74, 880), '12×', font=font(31), fill=ink)
    d.rectangle((175, 888, 232, 911), outline=ink, width=3)
    for x in range(179, 230, 7):
        d.line((x, 889, x-4, 910), ink, 2)
    d.rounded_rectangle((158, 877, 176, 922), 4, outline=ink, width=3)
    d.text((376, 880), '1×', font=font(31), fill=ink)
    d.line([(468, 877), (468, 920), (596, 920)], ink, 12, joint='curve')
    d.line([(468, 877), (468, 920), (596, 920)], paper, 6, joint='curve')
    return finish('leaflet', page, .83)


def leaflet():
    # A folded A6 booklet with its outside edge curling away from the leaves.
    paper = K.material('nightstand_paper', (.74, .715, .68), .79)
    pages = [K.box('leaves', (-.052, -.074, 0), (.052, .074, .0015), paper, .00028, 2)]
    xz = [(-.0525, .0015), (-.03, .0026), (.005, .0015), (.028, .0023), (.045, .0045), (.0525, .006)]
    cover = K.extrude('cover', xz+[(x, z+.00023) for x, z in reversed(xz)], -.07425, .07425,
                      paper, axes='xzy')
    K.paint(cover, instructions(), lambda c,n: n.z > .8)
    pages.append(K.fit_uv(cover, (-.0525, -.07425), (.0525, .07425)))
    return [K.move(p, (-.345, -.027, 0), rot=(0, 0, -9)) for p in pages]


def hex_key():
    metal = K.material('nightstand_chrome', (.54, .53, .51), .26, .78)
    bend = [(.075+.006*sin(a), .006-.006*cos(a), .002) for a in np.linspace(0, pi/2, 9)]
    path = [(0, 0, .002), *bend, (.081, .025, .002)]
    section = [(.002/cos(pi/6)*cos(a), .002/cos(pi/6)*sin(a)) for a in np.arange(6)*pi/3+pi/6]
    return K.move(K.sweep('hex_key', path, section, metal, (0, 0, 1)), (.063, -.298, 0), rot=(0, 0, -16))


@K.model
def nightstand_table():
    laminate = grain((896, 896), (235, 232, 224), 2.4, 249, 1.2)
    d = ImageDraw.Draw(laminate)
    rng = np.random.default_rng(60)
    for x, y in rng.integers(50, 840, (42, 2)):
        d.line((x, y, x+rng.integers(-14, 16), y+rng.integers(-10, 10)), '#d6d2c9')
    white = finish('laminate', laminate, .43)
    trim = K.material('nightstand_abs', (.78, .76, .72), .39)
    steel = K.material('nightstand_base', (.31, .31, .30), .38, .62)
    # Extrude the perimeter so the body's support plane at z=0 has no central fan.
    top = K.extrude('disc', K.circle(.436, 96), -.026, 0, trim, .002, 3)
    K.paint(top, white, lambda c, n: n.z > .98)
    edge = K.revolve('edging', [(.436, -.023), (.4366, -.022), (.4366, -.005), (.436, -.004)], white, 96)
    foot = K.revolve('pedestal', [(0, -.74), (.26, -.74), (.26, -.732), (.253, -.729),
                                 (.055, -.711), (.045, -.704), (.045, -.048), (.06, -.034),
                                 (.148, -.033), (.148, -.026), (0, -.026)], steel, 40)
    return [K.box_uv(top, .91), edge, foot, *leaflet(), hex_key()]


def drawers():
    out = []
    shell = K.material('nightstand_shell', (.46, .445, .41), .48, .12)
    fronts = K.material('nightstand_drawers', (.64, .613, .56), .47, .09)
    pulls = K.material('nightstand_pull', (.88, .865, .81), .37, .2)
    dark = K.material('nightstand_reveal', (.137, .125, .11), .62)
    out.append(K.box('carcass', (-.206, .02, -.69), (.206, .547, -.06), shell, .004, 2))
    out.append(K.box('recess', (-.193, .016, -.68), (.193, .02, -.069), dark))
    for x in (-.164, .164):
        for y in (.054, .49):
            out.append(K.move(K.revolve('glide', [(0, 0), (.025, 0), (.025, .02), (.016, .026),
                                                   (.016, .05), (0, .05)], dark, 12), (x, y, -.74)))
    for i in range(4):
        z = -.676+i*.152
        out.append(K.box('drawer', (-.188, -.004, z), (.188, .016, z+.144), fronts, .003, 2))
        # A bent pull with a rectangular section and two mounting plates.
        h = z+.084
        for x in (-.067, .067):
            out.append(K.box('mount', (x-.011, -.009, h-.014), (x+.011, -.004, h+.014), pulls, .002, 2))
        path = [(-.067, -.009, h), (-.067, -.032, h), (-.065, -.038, h), (-.06, -.04, h),
                (.06, -.04, h), (.065, -.038, h), (.067, -.032, h), (.067, -.009, h)]
        out.append(K.sweep('pull', path, K.rounded_rect((-.007,-.005), (.007,.005), .002, 2), pulls, (0,0,1)))
    return [K.move(p, (-.346, .776, 0)) for p in out]


def bench():
    white = K.material('nightstand_desk', (.90, .89, .86), .55)
    frame = K.material('nightstand_frame_enamel', (.14, .14, .145), .42, .28)
    out = [K.box('desk', (-.69, .685, -.036), (.91, 1.38, -.006), white, .003, 2)]
    for x in (-.65, .87):
        for y in (.726, 1.34):
            out.append(K.box('post', (x-.018, y-.018, -.74), (x+.018, y+.018, -.036), frame, .002, 2))
        out.append(K.box('support', (x-.016, .744, -.08), (x+.016, 1.322, -.036), frame))
    out.append(K.box('stretcher', (-.632, .716, -.078), (.852, .737, -.036), frame))
    return out+drawers()+carton()


def floor():
    # Multi-coloured loops on a charcoal ground, in short runs.
    pile = grain((768, 768), (51, 52, 48), 21, 41, 3)
    rng = np.random.default_rng(33)
    d = ImageDraw.Draw(pile)
    for x, y in rng.integers(0, 768, (84000, 2)):
        g = int(rng.choice([19, 35, 46, 59, 79, 102]))
        d.line((x, y, x+rng.integers(-2, 3), y+2), (g, g+1, g-4), 2)
    carpet = finish('loop', pile, .95)
    tape = K.material('nightstand_tape', (.94, .925, .835), .57)
    out = [K.box_uv(K.box('carpet', (-2.51,-2.51,-.81), (2.51,2.51,-.74), carpet), .87)]
    for angle, z in [(14, -.74), (104, -.7398)]:
        out.append(K.move(K.box('mark', (-.064, -.012, 0), (.064, .012, .0002), tape),
                          (-.78, .282, z), (0,0,angle)))
    return out


@K.model
def nightstand_room():
    wall = K.material('nightstand_plaster', (.824, .807, .77), .82)
    out = floor()+bench()
    out.append(K.box('ceiling', (-2.5,-2.5,2.17), (2.5,2.5,2.28), wall))
    trim = K.material('nightstand_skirting', (.28, .27, .255), .48)
    for theta in range(0, 360, 90):
        out.append(K.move(K.box('wall', (-2.4,2.4,-.74), (2.5,2.5,2.17), wall), rot=(0,0,theta)))
        out.append(K.move(K.box('skirting', (-2.39,2.39,-.74), (2.4,2.4,-.66), trim), rot=(0,0,theta)))
    for i, (x, y, rgb, power) in enumerate([
            (-.68, -.42, (1., .972, .93), 11.5),
            (.84, .32, (.974, .988, 1.), 10.2),
            (.01, 1.33, (1., .964, .91), 8.)]):
        diffuser = K.material(f'nightstand_light_{i}', rgb, .5, emit=power)
        out.append(K.box('fixture', (x-.27,y-.6,2.10), (x+.27,y+.6,2.17), wall, .004, 2))
        out.append(K.box('diffuser', (x-.246,y-.578,2.088), (x+.246,y+.578,2.1), diffuser))
    return out


def carton():
    """An opened end-loading box with folded tabs and a packing label."""
    board = grain((512, 512), (171, 133, 91), 8, 421, 2.4)
    kraft = finish('kraft', board, .86)
    cut = K.material('nightstand_fibre', (.52, .372, .209), .95)
    label = grain((1024, 144), (183, 144, 102), 7, 103, 2)
    d = ImageDraw.Draw(label)
    d.rectangle((46, 15, 432, 129), '#ece8d9')
    d.text((60, 23), 'KNARREVIK', font=font(34), fill='#211e1a')
    d.text((60, 74), '37 × 28 × 45 cm', font=font(19), fill='#211e1a')
    rng = np.random.default_rng(291)
    for x in range(302, 418, 4):
        d.line((x, 30, x, 114), '#211e1a', int(rng.integers(1, 4)))
    for x in (835, 876):
        d.line((x, 90, x, 52), '#332b1f', 6)
        d.polygon([(x-14, 53), (x+14, 53), (x, 35)], '#332b1f')
    d.line((812, 96, 899, 96), '#332b1f', 5)
    out = []
    for z in (0, .067):
        out.append(K.box('cardboard', (-.247,-.143,z), (.247,.143,z+.003), kraft, .0007, 2))
    out.append(K.box('box_end', (-.247,-.14,.003), (-.244,.14,.067), kraft))
    for y, sign in [(-.143, 1), (.14,-1)]:
        side = K.box('box_side', (-.247,y,.003), (.247,y+.003,.067), kraft)
        if sign == 1:
            K.paint(side, finish('carton', label, .84), lambda c, n: n.y < -.9)
            K.fit_uv(side, (-.247,.003), (.247,.067), axes=(0,2))
        out.append(side)
        tab = K.extrude('tab', [(0,.004), (.059,.004), (.069,.014), (.069,.056), (.058,.065), (0,.065)],
                        -.0015, .0015, kraft, axes='xzy')
        out.append(K.move(tab, (.247,y+.0015,0), (0,0,-sign*21)))
    flap = K.extrude('flap', [(0,-.134), (.062,-.134), (.072,-.119), (.072,.119), (.062,.134), (0,.134)],
                     0, .003, kraft)
    K.paint(flap, cut, lambda c, n: abs(n.z)<.1)
    out.append(K.move(flap, (.247, 0, .067), (0,-23,0)))
    out.append(K.box('fold', (-.245, .076, .070), (.245, .14, .072), kraft, .0008, 2))
    return [K.move(p, (.185, 1.046, -.006), (0,0,-8)) for p in out]
