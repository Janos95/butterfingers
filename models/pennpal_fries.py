"""The white table with toy dishes of the DROID recordings PennPAL+acda9df3+2023-07-14-16h-46m to 17h-02m: a cream bowl, cups, a grey plate, toy fries, and what stands around.
The oven, pot, pan, tray and basket on it are in breakfast_oven.py, motions.py and sink_basket.py.

Sizes: rims fitted as circles in both room cameras, checked in the wrist camera (1 pixel); the fries from the wrist picture."""
from math import sin

import numpy as np

from models import kit as K


@K.model
def toy_fry(length=.0540, w=.0140, wave=.0007):
    """A crinkled toy fry of hard yellow plastic, lying along x on z = 0; 13 rings of eight points."""
    y = K.material('toy_fry', (.88, .68, .0), .55)
    loops = []
    for i in range(13):
        a, e = -length/2+length*i/12, .0016 if i in (0, 12) else 0
        s = wave*(-1)**i if 0 < i < 12 else 0
        h, c = w/2-e, .0028
        loops.append([(a, u+s, v+w/2) for u, v in ((-h, -h+c), (-h+c, -h), (h-c, -h), (h, -h+c), (h, h-c), (h-c, h), (-h+c, h), (-h, h-c))])
    return [K.loft('fry', loops, y)]


@K.model
def small_cream_bowl(r=.0402, height=.0382, wall=.0018):
    """Small cream plastic bowl, round as a ball, on a foot ring; points every 4 mm, as the jaws need them at the rim."""
    q = np.array(K.smooth([(.0185, .0040), (.0255, .0070), (.0318, .0130), (.0362, .0210), (.0388, .0295), (r-.0001, height-.0010)], 3), float)*[1, 1]
    n = np.gradient(q, axis=0)
    n = np.column_stack([-n[:, 1], n[:, 0]])/np.hypot(*n.T)[:, None]
    keep = [0]
    for i in range(1, len(q)):
        if i == len(q)-1 or np.linalg.norm(q[i]-q[keep[-1]]) > .0036:
            keep.append(i)
    q, n = q[keep], n[keep]
    inn = [tuple(p) for p in (q+wall*n)[::-1]]
    out = [(0, .0014), (.0160, .0014), (.0168, 0), (.0185, 0), (.0190, .0012)]+[tuple(p) for p in q]
    return [K.revolve('bowl',
                      out+[(r-.0005, height-.0002), (r-wall*.6, height), (r-wall, height-.0006)]+inn[1:]+[(.0100, .0046), (0, .0044)],
                      K.material('cream_bowl', (.80, .78, .60), .22), 60)]


@K.model
def fry_plate(r=.1238, height=.0403, floor=.0880, wall=.0030, fries=()):
    """Deep grey plastic plate with a wide flat floor and two shallow rings where the wall begins; fries: (x, y, yaw) of toy fries that lie in it for good, one piece with it."""
    grey = K.material('fry_plate', (.215, .255, .240), .5)
    return [K.revolve('plate', [(0, 0), (floor-.010, 0), (floor-.006, .0012), (floor+.014, .0140), (r-.0100, height-.0140),
                                (r, height-.0012), (r-.0008, height), (r-wall+.0004, height), (r-wall, height-.0010),
                                (r-.0125, height-.0120), (floor+.0110, .0150), (floor+.0010, .0068), (floor-.0030, .0050),
                                (floor-.0055, .0056), (floor-.0080, .0040), (0, .0036)], grey, 72),
            *(K.move(toy_fry()[0], (x, y, .0037), (0, 0, a)) for x, y, a in fries)]


@K.model
def cup_in_cup(r=.0372, height=.1017, foot=.0245, up=.0190):
    """An orange plastic cup standing in a purple one, one piece: the inner one sticks out by `up`. z = 0 is the underside."""
    purple, orange = K.material('penn_purple', (.040, .018, .115), .65), K.material('penn_orange', (.85, .33, .0), .45)
    top, s = height-up, (r-.0012-foot)/(height-up)
    cup = K.revolve('cups', [(0, .0012), (foot-.004, .0012), (foot-.002, 0), (foot, .0008), (foot+s*top*.5, top*.5),
                             (foot+s*top, top-.0010), (foot+s*top-.0006, top), (r-.0028, top+.0002),
                             (r-.0002, height-.0012),
                             (r-.0008, height), (r-.0022, height-.0008), (foot+.002, up+.004), (foot-.001, up+.002), (0, up+.002)], orange, 48)
    K.paint(cup, purple, lambda c, n: c.z < top-.0002 and (c.x*n.x+c.y*n.y > 0 or c.z < .002))
    return [cup]


@K.model
def blue_desk_cup(r=.0387, height=.0790, foot=.0250, wall=.0018, rgb=(.012, .035, .30)):
    """Blue plastic cup, wider at the top; points every 4 mm in the top 32 mm, where the jaws hold its wall."""
    s, z = (r-foot)/height, np.r_[.002, .016, .031, np.arange(height-.032, height-.001, .004)]
    out = [(0, 0), (foot-.0015, 0), *((foot+s*a, a) for a in z), (r-.0004, height-.0004), (r-wall/2, height)]
    inside = [(foot+s*a-wall, a) for a in z[::-1] if a > .004]
    return [K.revolve('cup',
                      [*out, (r-wall+.0002, height-.0004), *inside, (foot-wall, .0045), (foot-wall-.003, .0030), (0, .0030)],
                      K.material('penn_cup_blue', rgb, .35), 60)]


@K.model
def teal_kettle(r=.0600, height=.0780):
    """Toy kettle of teal plastic, open at the top, with a short grey-tipped spout towards +x and a tall grey handle over it."""
    teal, grey = K.material('toy_teal', (.02, .34, .42), .22), K.material('toy_grey', (.50, .51, .54), .45)
    pot = K.revolve('kettle', [(0, 0), (r-.004, 0), (r, .004), (r-.001, .020), (r-.012, .055), (r-.022, height-.002),
                               (r-.023, height), (r-.026, height), (r-.026, height-.003), (r-.016, .053), (r-.006, .020),
                               (r-.006, .006), (0, .005)], teal, 48)
    K.join(pot, K.sweep('spout', [(r-.012, 0, .040), (r+.012, 0, .058), (r+.026, 0, .074)], K.circle(.0105, 14), teal, up=(0, 1, 0)))
    K.join(pot, K.sweep('handle', K.smooth([(-r+.024, 0, height-.004), (-r+.016, 0, height+.030), (-.012, 0, height+.052),
            (.020, 0, height+.048), (.030, 0, height+.030)], 5), K.rounded_rect((-.0035, -.0075), (.0035,
            .0075), .002, 2), grey, (0, 1, 0)))
    return [pot]


@K.model
def fry_table_things():
    """What lies about and is not touched, one still life; x and y are the arm's, z = 0 the table: red plate, tin of peas, burger on a blue plate, corn cob in its leaves, a lying ketchup bottle, a yellow and black
    screwdriver, a glass lid, a scrap of dark paper, a battery and marks of black tape."""
    M, B = K.material, K.box
    red, blue = M('penn_red', (.74, .035, .012), .28), M('penn_blue', (.012, .20, .30), .3)
    black, tape = M('penn_black', (.022, .022, .025), .4), M('penn_tape', (.016, .016, .018), .7)
    dish = lambda n, r, h, m: K.revolve(n, [(0, 0), (r*.70, 0), (r-.0008, h-.0015), (r-.0012, h), (r-.0030, h), (r*.68, .0030), (0, .0030)], m, 48)
    parts = [K.move(dish('red_plate', .0469, .0165, red), (.806, -.398, .0002)), K.move(dish('blue_plate', .0880, .0140, blue), (.416, -.386, .0002))]
    tin = K.revolve('tin',
                    [(0, 0), (.0345, 0), (.0350, .001), (.0350, .083), (.0345, .084), (.0330, .084), (.0325, .0815), (0, .0815)],
                    M('penn_label', (.52, .54, .34), .6), 40)
    K.paint(tin, M('penn_leaf', (.17, .24, .10), .6), lambda c, n: c.z < .038+.010*sin(3*np.arctan2(c.y, c.x)) and c.x*n.x+c.y*n.y > .5*np.hypot(c.x, c.y))
    K.paint(tin, M('penn_tin', (.16, .16, .16), .4, .6), lambda c, n: c.z > .080)
    parts.append(K.move(tin, (.526, -.456, .0002)))
    corn = K.revolve('corn',
                     [(0, 0), (.0140, 0), (.0195, .003), (.0205, .012), (.0235, .030), (.0225, .055), (.0130, .078), (0, .084)],
                     M('penn_husk', (.02, .36, .11), .5), 24)
    K.paint(corn, M('penn_corn', (.78, .47, .04), .5), lambda c, n: c.z < .010)
    parts.append(K.move(corn, (.665, -.445, .0238), (90, 0, 38)))
    ket = K.revolve('ketchup', [(0, 0), (.0180, 0), (.0200, .002), (.0200, .075), (.0100, .098), (.0090, .122), (0, .124)], red, 28)
    K.paint(ket, M('penn_white', (.72, .70, .64), .5), lambda c, n: .020 < c.z < .060)
    parts.append(K.move(ket, (.556, -.596, .0203), (90, 0, -38)))
    parts += [K.move(B('grip', (-.050, -.021, 0), (.050, .021, .040), black, .012, 3), (.396, -.566, .0002),
                     (0, 0, -48)), K.move(K.revolve('blade', [(0, 0), (.0035, 0), (.0035, .070), (0, .070)], M('penn_steel', (.5, .5, .5), .3, .7), 12),
                     (.4300, -.6050, .0200), (90, 0, 42)),
              K.move(B('band', (-.016, -.0216, .0403), (.016, .0216, .0420), M('penn_yellow', (.80, .52, .01), .4), .0006, 1),
                     (.396, -.566, .0002), (0, 0, -48)),
              K.move(K.revolve('lid',
                               [(0, 0), (.0430, 0), (.0440, .001), (.0430, .0025), (.0200, .0075), (.0060, .0090), (.0065, .0180), (0, .0190)],
                               M('penn_glass', (.36, .37, .36), .15), 40), (.956, -.627, .0002)),
              K.move(K.extrude('paper', [(-.036, -.022), (.030, -.030), (.037, .020), (-.024, .029)], .0002, .0045,
                               M('penn_card', (.055, .055, .070), .7), .0008, 1), (.751, -.286, 0), (0, 0, -60)),
              K.move(K.extrude('scrap', [(-.030, -.010), (.030, -.012), (.024, .008), (-.012, .012)], .0002, .0030, M('penn_scrap', (.55, .55, .55), .7)),
                     (.7105, -.3130, 0), (0, 0, -60)),
              K.move(K.revolve('battery', [(0, 0), (.0070, 0), (.0070, .0490), (.0028, .0492), (.0028, .0505), (0, .0505)], black, 16),
                     (.790, .088, .0073), (90, 0, 12))]
    for i, (x, y, a, b, t) in enumerate(((.7886, -.1493, .024, .021, 30), (.899, -.198, .024, .017, 20),
            (.945, -.212, .020, .014, 24), (1.037, -.242, .019, .014, 24), (1.205, -.090, .019, .014, 24),
            (1.192, -.126, .019, .014, 24),
                                         (.362, -.132, .120, .034, -18), (.341, -.060, .070, .034, -18),
                                         (.361, -.221, .030, .012, 30), (.350, -.196, .022, .012, -20),
                                         (.554, .543, .030, .040, -18), (.445, .242, .030, .040, -18))):
        parts.append(K.move(B(f'tape_{i}', (-a/2, -b/2, .0001), (a/2, b/2, .0006), tape), (x, y, 0), (0, 0, t)))
    return parts


@K.model
def fry_saucepan(r=.0555, height=.0800, wall=.0030, foot=.0490):
    """Small black toy saucepan with a flat grey handle towards +x (star-shaped eye at .1145) and a short grey tab opposite. Handle measured in the wrist picture (23 mm wide, end at .1295); points every 4 mm along it for the jaws."""
    black, grey = K.material('toy_pot_black', (.030, .030, .036), .22), K.material('toy_grey', (.50, .51, .54), .45)
    pot = K.revolve('saucepan', [(0, 0), (foot-.006, 0), (foot-.0015, .0012), (foot+.0012, .0050), (r-.0004, height-.010), (r, height-.0012), (r-.0008, height), (r-wall+.0006, height), (r-wall, height-.0012), (r-wall-.0004, height-.010),
                                 (foot+.0012-wall, .0075), (foot-.0045, .0040), (foot-.009, .0030), (0, .0030)], black, 72)
    half = [(r-.0010, .0205), (.0600, .0175), (.0650, .0155), (.0700, .0140), (.0750, .0132), (.0790, .0127), *((x, w) for x, w in zip(np.arange(.0830, .1191, .0040), (.0122, .0119, .0117, .0116, .0115, .0115, .0115, .0116, .0117, .0118))),
            (.1220, .0112), (.1250, .0100), (.1275, .0080), (.1290, .0052), (.1295, .0020)]
    rim = [(x, -w) for x, w in half]+[(x, w) for x, w in half[::-1]]
    inset = [(x-(.0008 if x > .12 else 0), w-np.sign(w)*.0008) for x, w in rim]
    top = height-.0067
    grip = K.loft('grip', [[(x, w, top-.0085) for x, w in inset], [(x, w, top-.0077) for x, w in rim], [(x, w, top-.0042) for x, w in rim], [(x, w, top-.0008) for x, w in rim], [(x, w, top) for x, w in inset]], grey)
    K.cut(grip, K.move(K.extrude('eye', K.circle(.0032, 10), 0, .2, grey), (.1145, 0, 0)))
    tab = K.extrude('tab', [(-r+.0010, -.0150), (-r-.0100, -.0110), (-r-.0165, -.0085), (-r-.0200, 0), (-r-.0165, .0085), (-r-.0100, .0110), (-r+.0010, .0150)][::-1], top-.0070, top, grey, .0008, 1)
    K.cut(tab, K.move(K.extrude('eye', K.circle(.0030, 10), 0, .2, grey), (-r-.0110, 0, 0)))
    return [K.join(K.join(pot, grip), tab)]


@K.model
def fry_tray(height=.0340):
    """Black oven tray with bowed ends, long side along x, 257 x 153 mm at the rim (outline measured in three wrist pictures and a room picture), with the ribs on one half of its floor."""
    black = K.material('breakfast_tray_black', (.04, .042, .048), .28)
    end = (0, 0), (.0250, .0015), (.0400, .0055), (.0500, .0095), (.0600, .0155), (.0690, .0240), (.0745, .0330), (.0765, .0430)   # across, and how far the end lies back there
    def ring(d, z):
        f, q = (.0765-d)/.0765, []
        half = [(.1285-d-b*f, a*f) for a, b in end]
        for sx, sy in ((1, 1), (-1, 1), (-1, -1), (1, -1)):
            e = [(sx*x, sy*y, z) for x, y in half]
            q += e[1:] if sx*sy > 0 else e[:0:-1]
        return q
    ribs = [K.box(f'rib_{i}', (x-.0012, -.050, .0036), (x+.0012, .050, .0052), black) for i, x in enumerate(np.arange(.004, .090, .012))]
    return [K.loft('tray', [ring(.0210, 0), ring(.0190, .0012), ring(.0135, height-.0090), ring(.0030, height-.0060),
                            ring(0, height-.0035), ring(.0008, height-.0008), ring(.0040, height),
                            ring(.0110, height-.0016), ring(.0135, height-.0050), ring(.0215, .0055),
                            ring(.0245, .0040)], black), *ribs]


@K.model
def fry_table():
    """What else lay on the table on 20 June 2023 and is not touched, one still life; x and y are the arm's, z = 0 the table: a red plate with a cream bowl of a green pepper and a banana, a blue plate for the burger, a small can on its side,
    a scrap of dark card, a toy fry at the edge and marks of black tape."""
    M = K.material
    red, blue, tape = M('penn_red', (.74, .035, .012), .28), M('penn_blue', (.012, .20, .30), .3), M('penn_tape', (.016, .016, .018), .7)
    dish = lambda n, r, h, m: K.revolve(n, [(0, 0), (r*.70, 0), (r-.0008, h-.0015), (r-.0012, h), (r-.0030, h), (r*.68, .0030), (0, .0030)], m, 48)
    parts = [K.move(dish('red_plate', .0560, .0120, red), (.812, -.262, .0002)), K.move(dish('blue_plate', .0800, .0120, blue), (.424, -.338, .0002)), K.move(small_cream_bowl()[0], (.829, -.255, .0034))]
    egg = lambda n, a, b, m: K.revolve(n, [(0, -a), (b*.5, -a*.87), (b*.87, -a*.5), (b, 0), (b*.87, a*.5), (b*.5, a*.87), (0, a)], m, 20)
    parts += [K.move(egg('pepper', .034, .017, M('penn_pepper', (.03, .50, .12), .3)), (.823, -.243, .0440), (80, 0, 70)), K.move(egg('banana', .024, .014, M('penn_banana', (.80, .58, .03), .4)), (.848, -.268, .0395), (75, 0, 20))]
    can = K.revolve('can', [(0, -.0180), (.0115, -.0180), (.0123, -.0172), (.0123, .0172), (.0115, .0180), (0, .0180)], M('penn_can', (.70, .55, .16), .4), 28)
    K.paint(can, M('penn_can_end', (.10, .10, .11), .4), lambda c, n: abs(c.z) > .0172)
    parts.append(K.move(can, (.474, -.274, .0126), (90, 0, 8)))
    parts.append(K.move(K.extrude('card', [(-.036, -.016), (.036, -.018), (.030, .016), (-.030, .018)], .0002, .0045, M('penn_card', (.055, .055, .070), .7), .0008, 1), (.713, -.203, 0), (0, 0, 80)))
    parts.append(K.move(toy_fry(.050, .013)[0], (.3465, -.1700, .0007), (0, 0, 101)))
    for i, (x, y, a, b, t) in enumerate(((.2595, -.0965, .052, .0490, 2), (.2875, -.1475, .1085, .0480, 2), (.2420, .1925, .0340, .0500, 5))):
        parts.append(K.move(K.box(f'tape_{i}', (-a/2, -b/2, .0001), (a/2, b/2, .0006), tape), (x, y, 0), (0, 0, t)))
    return parts
