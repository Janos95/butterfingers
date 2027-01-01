"""Food processor in five parts (HD-EPIC P01-20240203-132119, 686 to 811 s). Outer sizes of block and bowl from the video (+-2 to 5 %); what is new here:
the knife comes apart into the ring with the blades and the tower, the lid, the ribs of the shaft. Heights in mm: DECK 145 of the block, everything of bowl and lid over it. What nobody sees in the film is a guess: see sims/processor_together/processor_together.py."""
from math import cos, pi, sin

import numpy as np

from models import kit as K, processor_labels as finish
from models.processor_blade import _crescent
from models.processor_and_chess import DECK, HIGH, _arc, wide_processor, rows

FLOOR, TUBE, TOWER = 18.5, 76., 104.                     # the bowl's floor and the top of its tube over the deck, height of the tower
RIBS = (77.5, 88.)                                       # the shaft's four ribs, over the deck
SLOTS = (0, 120, 240)                                    # directions of the tower's three tabs
wall = lambda z: 81.5+5.5*z/114                          # outside of the bowl


@K.model
def processor_block():
    """Motor block with the shaft's four ribs."""
    parts = finish.motor()
    for part in wide_processor():
        if part.name == 'step':
            finish.drive_surface(part)
        if part.name.startswith(('step', 'lug_', 'stop_', 'foot_')):
            parts.append(part)
    black, white = K.material('c3_drive', (.09, .09, .105), .26), K.material('chess_tip', (.75, .75, .72), .4)
    prof = [(0, 13.5), (10.6, 13.5), (10.5, 16)]+[(10.5, z) for z in rows(24, 72, 8)]+[(10.4, 74), (7.4, 76),
            (7., 76.6)]+[(7., z) for z in (80, 84, 88, 91)]+[(6.4, 92), (4.2, 93),
            (4., 94)]+[(4., z) for z in rows(100, 130, 6)]+[(0, 130)]
    shaft = K.revolve('shaft', K.mm([(r, DECK+z) for r, z in prof]), black, 48)
    for k in range(4):
        a, (lo, hi) = 90*k, RIBS
        shaft = K.join(shaft, K.move(K.loft('rib', [[(x/1e3, -w/1e3, (DECK+z)/1e3), (x/1e3, w/1e3, (DECK+z)/1e3),
                (.005, w/1e3, (DECK+z)/1e3), (.005, -w/1e3, (DECK+z)/1e3)] for z, x, w in ((lo-1, 11., 1.7),
                (hi-1.2, 11., 1.7), (hi, 10., 1.1))], black), rot=(0, 0, a)))
    tip = K.revolve('tip', K.mm([(0, DECK+129.9), (3.4, DECK+129.9), (3.4, DECK+135), (2.2, DECK+136.5), (0, DECK+136.5)]), white, 24)
    return [*parts, shaft, tip]


@K.model
def processor_bowl():
    """Clear bowl, handle to +x; a slimmer tube (29 across), and under its rim three ledges that hold the lid down. z = 0 comes to stand on the deck."""
    clear, thick = K.material('c3_clear', (.906, .936, .977), .052, clear=.978), K.material('c3_thick', (.8, .865, .928), .066, clear=.91)
    w = wall
    out = [(79.4, 0), (81.0, 0)]+[(w(z), z) for z in rows(1, 110, 11)]+[(88.2, 112), (88.6, 113), (88.6, 117.2), (87.8, HIGH)]
    inner = [(85.0, HIGH), (84.4, 117.2), (84.4, 112)]+[(w(z)-2.6, z) for z in rows(104, 24, 11)]+[(76.5, FLOOR+.4),
             (74., FLOOR), (60, FLOOR), (40, FLOOR), (18., FLOOR), (15.2, FLOOR+1)]
    tube = [(14.6, z) for z in rows(24, 74, 5)]+[(14.4, TUBE-.4), (14., TUBE), (12.6, TUBE),
            (12., TUBE-.4)]+[(12., z) for z in rows(73, 22, 7)]+[(12.2, 17), (13.4, 16)]
    under = [(40, 16), (62.6, 16), (62.6, 9), (62.6, 1.5), (63, 1), (65, 1), (65.2, 1.5), (65.2, 16), (79.2, 16), (79.2, 6)]
    parts = [K.revolve('bowl', K.mm(out+inner+tube+under), clear, 96)]
    finish.refine_bowl(parts[0])
    finish.bowl_edges(parts[0])
    for k in range(4):
        parts.append(_arc(f'lug_{k}', 57.3, 63., 6., 9.9, 45+90*k-14, 45+90*k+14, clear, 3.5, .4))
    for k in range(3):                                   # the lid's tabs go down between the ledges and under them by a turn to the right, up to the stops
        a = 25+120*k
        parts.append(_arc(f'ledge_{k}', 80.4, 84.6, 104.2, 107.6, a-22, a+22, clear, 3.5, .5))
        parts.append(_arc(f'stop_{k}', 80.4, 84.6, 97., 104.6, a-22, a-18, clear, 2.))
    parts.append(K.loft('post', [[((w(z)-1.2)/1e3, -.008, z/1e3), (.100, -.008, z/1e3), (.100, .008, z/1e3),
                                  ((w(z)-1.2)/1e3, .008, z/1e3)] for z in rows(10, 110, 11)], thick))
    path = K.smooth([(.099, 0, .0995), (.120, 0, .1020), (.145, 0, .0995), (.1565, 0, .0850), (.1560, 0, .0590),
                     (.1520, 0, .0330), (.1430, 0, .0190), (.1220, 0, .0165), (.099, 0, .0165)], 4)
    parts.append(K.sweep('handle', path, K.rounded_rect((-.010, -.0065), (.010, .0065), .004, 3), thick, up=(0, 1, 0)))
    return parts


def _blade(r, a):
    """Ease only the free arcs outside the hub, keeping the flat tip
    and all the original points. Follow the original die curve up to 90 µm
    from the old chord, measured normal to the chord at the new sample.
    """
    outline = []
    fine = np.asarray(_crescent(r, .072, a, a+105, .022, n=28))
    for side in np.split(fine, 2):
        for p, q, end in zip(side[::2], side[1::2], side[2::2]):
            outline.append(p)
            if min(np.linalg.norm(p), np.linalg.norm(end)) > .037:
                d = end-p
                foot = p + d*((q-p)@d/(d@d))
                outline.append(foot+(q-foot)*min(1., .00009/np.linalg.norm(q-foot)))
        outline.append(side[-1])
    return outline


@K.model
def processor_ring():
    """The ring with the two blades, 144 from tip to tip, 30 high. The tower comes in from above, its tabs through three slots, and turns to the right in the hollow under them up to the stops."""
    black, steel = K.material('c3_black', (.061, .057, .077), .188), K.material('c3_blade', (.85, .854, .87), .32, .79)
    ring = K.revolve('ring', K.mm([(28.6, 0), (35.6, 0), (36.4, .8), (36.4, 6), (34.6, 7.6), (34.5, 15), (31.8, 17),
                                   (31.6, 23), (31.2, 29), (30.4, 30), (26.2, 30), (25.3, 29), (25.3, 22), (25.3, 15),
                                   (25.3, 7.2), (28.6, 7.2)]), black, 96)
    for a in SLOTS:
        K.cut(ring, _arc('slot', 20., 28.6, 7., 31., a-12.5, a+12.5, black, 2.5))
        ring = K.join(ring, _arc('stop', 25.3, 29.2, .1, 7.6, a+13.5, a+66.5, black, 3.5))
    low = K.extrude('blade_low', _blade(.034, 180), .0008, .0023, steel)
    high = K.extrude('blade_high', _blade(.033, 0), .0095, .0110, steel)
    finish.brushed_blades(low, high)
    finish.coupling(ring)
    return [ring, low, high]


@K.model
def processor_tower():
    """The tower, 104 high: a foot 49 across with three tabs, a tapering body, a neck 16 thick; hollow for the bowl's tube, above it a bore with four grooves for the shaft's ribs, a hole for the shaft's tip."""
    black = K.material('c3_black', (.061, .057, .077), .188)
    top = TUBE+1.5-FLOOR                                 # where the wide hollow ends: ribs that do not meet the grooves hold the tower up here
    out = [(23.8, 0), (24.6, .8)]+[(24.6, z) for z in (7, 14)]+[(24., 15), (21.4, 16), (21., 24), (20.8, 34),
           (20.6, 46), (19., 58), (17.4, 70), (15.6, 79.5), (14.6, 81), (8.6, 81.6),
           (8.2, 82.4)]+[(8.2, z) for z in rows(86, 102, 4)]+[(7.6, TOWER), (5.2, TOWER)]
    inn = [(4.7, TOWER-.5)]+[(4.7, z) for z in rows(98, 80, 6)]+[(5., 76.5), (7.4, 75.5), (7.4, 70), (7.4, 64),
            (8.2, top), (15.4, top), (15.6, top-.6)]+[(15.6, z) for z in rows(50, 2, 8)]+[(16.2, 0)]
    tower = K.revolve('tower', K.mm(out+inn), black, 96)
    lo, hi = top-.5, RIBS[1]-FLOOR+1.
    for k in range(4):
        K.cut(tower, K.move(K.box('groove', (.004, -.0021, lo/1e3), (.0115, .0021, hi/1e3), black), rot=(0, 0, 90*k+45)))
    for a in SLOTS:
        tower = K.join(tower, _arc('tab', 23.5, 28., 1., 6.4, a-10, a+10, black, 2.5, .4))
    finish.coupling(tower)
    return [tower]


@K.model
def processor_lid():
    """Clear lid, 178 across, z = 0 comes to lie on the bowl's rim; a skirt with three tabs below, a hollow cone over the shaft, a black chute 44 x 62 and 95 high, its middle 48 beside the axis on +x."""
    clear, black = K.material('c3_clear', (.906, .936, .977), .052, clear=.978), K.material('food_processor_chute', (.05, .05, .055), .12)
    lid = K.revolve('lid', K.mm([(14, 0), (40, 0), (74, 0), (76.6, -.6), (76.8, -10), (76.8, -19), (77.2, -19.5),
                                 (79., -19.5), (79.4, -19), (79.4, -10), (79.4, 0), (88.8, 0), (89.4, .6), (89.4, 2),
                                 (88.6, 2.8), (60, 2.8), (30, 2.8), (17, 2.8), (14., 9), (9.4, 11), (8.2, 13),
                                 (7.6, 24), (8.6, 25), (8.6, 29), (7.8, 30), (0, 30),
                                 (0, 23), (5.4, 23), (5.6, 22), (5.6, 8.5), (6, 7.8), (10., 7.5), (10.6, 6.8), (11.4, 3)]), clear, 96)
    o = [(48+22*np.sign(cos(t))*abs(cos(t))**.75, 31*np.sign(sin(t))*abs(sin(t))**.75) for t in np.arange(48)*2*pi/48]
    q = [(48+19.4*np.sign(cos(t))*abs(cos(t))**.75, 28.4*np.sign(sin(t))*abs(sin(t))**.75) for t in np.arange(48)*2*pi/48]
    m = lambda P: [(x/1e3, y/1e3) for x, y in P]
    K.cut(lid, K.extrude('hole', m(q), -.03, .05, clear))
    chute = K.extrude('chute', m(o), .0004, .095, black, .0008, 2)
    K.cut(chute, K.extrude('hollow', m(q), -.03, .15, black))
    tabs = [_arc(f'tab_{k}', 78., 83., -19.4, -14.8, 120*k-12, 120*k+12, clear, 3., .5) for k in range(3)]
    finish.lid_print(lid)
    finish.lid_edges(lid)
    finish.coupling(chute, .048)
    return [lid, chute, *tabs]
