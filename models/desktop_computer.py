"""IndEgo task 22, a service bench and open desktop. Dimensions below in mm.

The contact parts come from the original builders. Printed details and all
surface maps are generated here. Ratings, layout and serials are illustrative.
"""
from math import cos, pi, sin
from random import Random

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from models import kit as K, stool_and_tools, coffee_and_tools, memory_slot
from models.kit import model
from models.coffee_and_tools import mm


def mat(name, rgb, rough=.5, metal=0):
    return K.material('desktop_'+name, rgb, rough, metal)


def printed(name, im, rough=.5, metal=0, grain=0):
    path = K.TEX/f'desktop_{name}.png'
    if grain:
        noise = np.random.default_rng(22).normal(0, grain, (im.height, im.width, 1))
        im = Image.fromarray(np.clip(np.asarray(im)+noise, 0, 255).astype('uint8'))
    im.save(path)
    return K.material('desktop_'+name, rough=rough, metal=metal, image=path)


def ink(d, x, y, msg, size, color='#262935', anchor='la'):
    d.text((x, y), msg, font=ImageFont.load_default(size), fill=color, anchor=anchor)


def barcode(d, x, y, w, h):
    r = Random(x+y)
    end = x+w
    while x < end-6:
        width = r.choice([1, 2, 2, 3, 5])
        d.rectangle((x, y, x+width-1, y+h), '#24242a')
        x += width+r.choice([1, 2, 3])


def sticker(kind):
    im = Image.new('RGB', (900, 460), '#f2f1e9')
    d = ImageDraw.Draw(im)
    supply = kind == 'supply'
    d.rectangle((15, 15, 884, 444), outline='#353841', width=2)
    ink(d, 32, 26, 'SWITCHING POWER SUPPLY' if supply else 'SERIAL ATA    /    7200 RPM', 32)
    ink(d, 867, 24, '320 W' if supply else '500 GB', 40, anchor='ra')
    ink(d, 34, 71, 'MODEL   ATX-320A    REV 03' if supply else 'MODEL   HD-500   3.5"    6 Gb/s', 22)
    barcode(d, 562, 74, 296, 32)
    ink(d, 560, 111, 'P/N  612840-001      S/N 81004E7', 17)
    if supply:
        ink(d, 34, 111, 'AC INPUT     100–240 V ~   6 A   50–60 Hz', 20)
        for x in range(30, 871, 140):
            d.line((x, 151, x, 248), '#45484e', 2)
        for y in (151, 198, 248):
            d.line((30, y, 870, y), '#45484e', 2)
        for i, (v, a) in enumerate(zip(['DC OUT', '+12 VA', '+12 VB', '+5 V', '+3.3 V', '+5 VSB'],
                                       ['MAX', '16 A', '16 A', '14 A', '10 A', '2.5 A'])):
            ink(d, 100+140*i, 176, v, 22, anchor='mm')
            ink(d, 100+140*i, 224, a, 21, anchor='mm')
    else:
        for i, msg in enumerate(['S/N  3TC84718', 'LBA  976773168', 'DATE  2014-09']):
            ink(d, 34, 128+i*43, msg, 22)
            barcode(d, 250, 128+i*43, 290, 33)
        ink(d, 580, 165, '+5 V     0.45 A', 22)
        ink(d, 580, 202, '+12 V   0.55 A', 22)
    d.polygon([(34, 346), (67, 280), (100, 346)], '#ffcf25', outline='#29292e', width=5)
    ink(d, 67, 324, '!', 35, anchor='mm')
    for k, line in enumerate(['CAUTION    DO NOT OPEN', 'No user serviceable parts inside.', 'Refer servicing to qualified personnel.']):
        ink(d, 116, 266+28*k, line, 21)
    ink(d, 702, 271, 'CE', 67)
    ink(d, 802, 303, 'RoHS', 22)
    barcode(d, 34, 370, 391, 50)
    ink(d, 450, 370, 'SERIES  04   /   ASSEMBLED IN CHINA', 20)
    ink(d, 450, 400, 'PRODUCT OF CHINA       94V-0      14 36', 17)
    return printed(kind, im if supply else im.transpose(Image.Transpose.ROTATE_90), .62)


def board_print():
    """Solder mask, parallel buses, via fields, surface mount lands and silkscreen."""
    im = Image.new('RGB', (2040, 2016), '#174d43')
    d = ImageDraw.Draw(im)
    r = Random(19)
    silk, pad = '#d0d7bd', '#ceb070'

    def xy(x, y):
        return round((x+200)*8), round((92-y)*8)

    def via(x, y, size=4):
        d.ellipse((x-size, y-size, x+size, y+size), '#102b29', outline=r.choice(['#7b977b', '#84917c', pad]))

    for _ in range(105):
        x, y = r.randrange(2040), r.randrange(2016)
        dx, dy = r.choice([-1, 1]), r.choice([-1, 1])
        a, b, c = r.randrange(60, 380), r.randrange(45, 200), r.randrange(100, 410)
        for j in range(r.randrange(3, 14)):
            pts = [(x, y), (x+a*dx, y), (x+(a+b)*dx, y+dy*b), (x+(a+b+c)*dx, y+dy*b)]
            d.line(pts, r.choice(['#266452', '#123c37', '#326451', '#225642']), 3)
            via(x, y)
            via(*pts[-1])
            y += 7*dy
            a -= 3
    for x, y, w, h, msg in [(-4, -5, 9, 152, 'DIMM 1'), (-68, -108, 29, 28, 'BAT1'),
                             (33, -112, 19, 11, 'SATA 0'), (-72, -50, 13, 9, 'CPU FAN'),
                             (-84, 16, 78, 78, 'CPU1'), (28, 66, 14, 14, 'ATX 12V'),
                             (-146, -141.5, 71, 10, 'PCIEX16'), (-146, -114.5, 71, 10, 'PCI1'),
                             (-157.5, -86.5, 47, 10, 'PCIEX1')]:
        x0, y0 = xy(x-w/2, y+h/2)
        x1, y1 = xy(x+w/2, y-h/2)
        d.rectangle((x0, y0, x1, y1), '#163e35', outline=silk, width=2)
        ink(d, x0, y1+6, msg, 16, silk)
    for x, y, cols, rows in [(-193, -51, 12, 5), (-51, -87, 16, 3), (6, 71, 2, 24),
                              (-190, 84, 29, 2), (-177, -124, 24, 2), (-109, -68, 6, 9)]:
        u, v = xy(x, y)
        for i in range(cols):
            for j in range(rows):
                via(u+20*i, v+20*j, 6)
    for x, y in [(-191, 6), (-188, -152), (-182, 86), (46, 85), (44, -149), (-38, -20)]:
        u, v = xy(x, y)
        d.ellipse((u-33, v-33, u+33, v+33), '#c19a56', outline=silk, width=3)
        for i in range(8):
            via(u+26*cos(i*pi/4), v+26*sin(i*pi/4))
    for _ in range(115):
        u, v = r.randrange(16, 1990), r.randrange(15, 1930)
        for i in range(r.randrange(2, 7)):
            y = v+13*i
            d.rectangle((u, y, u+24, y+9), '#99a399')
            d.rectangle((u+5, y, u+19, y+9), r.choice(['#9e7853', '#272d2e', '#c6a473']))
        ink(d, u, v-15, 'R'+str(r.randrange(10, 999)), 11, silk)
    for x in [-8, 0]:
        for i in range(144):
            u, v = xy(x, 59-i*.9)
            d.rectangle((u-5, v-2, u+5, v+2), '#bbbfaf')
    ink(d, *xy(-185, -62), 'SYSTEM BOARD    REV 1.2', 24, silk)
    ink(d, *xy(-185, -67), 'E93839   94V-0     1416', 19, silk)
    ink(d, *xy(-118, -145), 'CE', 52, silk)
    return printed('mask', im, .41, .12)


def face(ob, material, low, high, axes=(0, 1)):
    ob.data.materials[0] = material
    return K.fit_uv(ob, np.array(low)*.001, np.array(high)*.001, axes)


@model
def memory():
    """Same DDR4 bar and edge contacts, with lettering on the sticker and individual gold fingers."""
    ob = memory_slot.green_memory_module()[0]
    im = Image.new('RGB', (1064, 112), '#f0efdc')
    d = ImageDraw.Draw(im)
    ink(d, 13, 7, '4GB 1Rx8 PC4-2133P-UA0-10', 33)
    ink(d, 13, 55, 'MTA 8ATF51264AZ   1510    1.2V', 25)
    barcode(d, 565, 12, 380, 55)
    ink(d, 570, 73, 'B3902A16    00871  /  03', 20)
    ink(d, 966, 19, 'CE', 48)
    for i, m in enumerate(ob.data.materials):
        if m.name == 'grinder_label':
            ob.data.materials[i] = printed('dimm', im, .59)
        elif m.name == 'grinder_gold':
            strip = Image.new('RGB', (2016, 12), '#dfb34e')
            draw = ImageDraw.Draw(strip)
            for j in range(144):
                draw.rectangle((14*j, 0, 14*j+2, 11), '#124a30')
            ob.data.materials[i] = printed('fingers', strip, .32, .72)
    uv = ob.data.uv_layers.new(name='UVMap').data
    for f in ob.data.polygons:
        sticker_face = ob.data.materials[f.material_index].name == 'desktop_dimm'
        for li in f.loop_indices:
            _, y, z = ob.data.vertices[ob.data.loops[li].vertex_index].co
            uv[li].uv = ((y+.040)/.076, (z-.011)/.008) if sticker_face else ((y+.0648)/.1296, 0)
    return [ob]


@model
def desktop_cell():
    parts = coffee_and_tools.coffee_cell()
    im = Image.new('RGB', (360, 360), '#c3c2bb')
    d = ImageDraw.Draw(im)
    d.ellipse((20, 20, 340, 340), outline='#93948f', width=3)
    for y, size, msg in [(153, 34, 'LITHIUM'), (202, 45, 'CR2032'), (255, 31, '3 V')]:
        ink(d, 180, y, msg, size, '#595c5b', 'mm')
    cell = parts[0]
    face(cell, printed('cell', im, .31, .76, 4), (-10, -10), (10, 10))
    for f in cell.data.polygons:
        if f.normal.z < .99 or f.center.z < .003:
            for i in f.loop_indices:
                cell.data.uv_layers.active.data[i].uv = (.5, .1)
    return parts


@model
def black_cover():
    """Black powder coat with a pale rectangular wear patch, as on the loose panel in frame 44."""
    panel, tub = stool_and_tools.tower_cover()
    im = Image.new('RGB', (1219, 1049), '#25252c')
    d = ImageDraw.Draw(im)
    d.rounded_rectangle((69, 757, 265, 965), 5, fill='#38383f', outline='#303038', width=4)
    r = Random(44)
    for _ in range(160):
        x, y = r.randrange(1219), r.randrange(1049)
        d.line((x, y, x+r.randrange(2, 29), y+r.randrange(-7, 10)), '#333338')
    for y in (28, 1019):
        d.ellipse((11, y-7, 25, y+7), fill='#a2a2a5', outline='#454448', width=2)
        d.line((15, y, 21, y), '#17181e', 2)
    face(panel, printed('powder', im, .51, .28, 2), (-217, -174.8), (189.3, 174.8))
    tub.data.materials[0] = mat('handle', (.077, .075, .088), .38)
    return [panel, tub]


def box(name, lo, hi, m, r=0):
    a, b = mm([lo, hi])
    return K.box(name, a, b, m, r*.001, 1)


def round_box(name, lo, hi, r, m):
    profile = K.rounded_rect(lo[:2], hi[:2], r, 3)
    return K.extrude(name, mm(profile), lo[2]*.001, hi[2]*.001, m)


def spin(name, x, y, profile, m, n=16):
    return K.move(K.revolve(name, mm(profile), m, n), (x*.001, y*.001, 0))


def wire(name, path, radius, m, steps=2):
    return K.sweep(name, K.smooth(mm(path), steps), K.circle(radius*.001, 7), m, (.22, .32, 1))


def screw(x, y, z, r=3):
    im = Image.new('RGB', (96, 96), '#b5b4b1')
    d = ImageDraw.Draw(im)
    d.ellipse((1, 1, 94, 94), outline='#787878', width=5)
    for bounds in ((39, 15, 57, 81), (15, 39, 81, 57)):
        d.rectangle(bounds, '#34353a')
    m = printed('cross', im, .33, .78)
    head = spin('screw', x, y, [(0, z), (r, z), (r, z+.7), (.81*r, z+1.45), (0, z+1.45)], m, 10)
    return face(head, m, (x-r, y-r), (x+r, y+r))


def fan(parts, black, zinc, frame, ring, hub):
    """Extruded cooler and a seven-blade fan. Preserve the original envelope and wire outlet."""
    parts.append(box('cold_plate', (-122, -22, 16.01), (-46, 54, 21), zinc, 1))
    parts.append(K.group('fins', [box('fin', (x, -21, 21.01), (x+1.25, 53, 46), zinc)
                                  for x in np.linspace(-121, -48.25, 26)]))
    first = len(parts)
    x, y = -84, 16
    # The SATA lead rolls over the top edge. Keep its perimeter and both rings.
    frame.data.materials[0] = black
    ring.data.materials[0] = black
    hub.data.materials[0] = mat('rotor', (.146, .145, .156), .57)
    K.cut(frame, spin('bore', x, y, [(0, 44), (32.5, 44), (32.5, 61), (33.5, 62), (33.5, 64), (0, 64)], black, 40))
    parts.extend([frame, ring, hub])
    # Other mounting corners carry the loose red cable.
    parts.append(screw(x+29.7, y-29.7, 62.01, 2.65))
    parts.append(spin('motor', x, y, [(0, 47), (14, 47), (14, 62), (0, 62)], black, 32))
    vanes = []
    for i in range(7):
        rings = []
        for t in (0, .35, .7, 1):
            radius = 14.21+17.6*t
            ring = []
            for u, dz in [(-1, 0), (0, 1), (1, 0), (1, .9), (0, 1.9), (-1, .9)]:
                a = 2*pi*i/7+.43*t*t+(.37-.11*t)*u
                ring.append((x+radius*cos(a), y+radius*sin(a), 54.5+u*(4+1.7*t)+dz))
            rings.append(mm(ring))
        vanes.append(K.loft('vane', rings, black))
    parts.append(K.group('impeller', vanes))
    parts.append(K.group('stator', [K.move(box('strut', (13, -1.5, 46.05), (33, 1.5, 47.5), black),
                                          (-.084, .016, 0), (0, 0, 45+90*i)) for i in range(4)]))

    # Second fan seen upright on the rear wall in frames 51 and 98.
    import bpy
    for original in parts[first:]:
        copy = original.copy()
        copy.data = original.data.copy()
        bpy.context.collection.objects.link(copy)
        K.move(copy, (.084, -.016, -.046))
        parts.append(K.move(copy, (-.2024, -.019, .095), (0, 90, 0)))
    # Only the CPU fan cap fills the wrist view. Leave the cable-bearing rim alone.
    cap = spin('cap_detail', x, y, [(0, 62.01), (14, 62.01), (14, 63.5), (0, 63.5)],
               hub.data.materials[0], 128)
    hub.data = cap.data
    bpy.data.objects.remove(cap, do_unlink=True)
    for y in (-57.05, 17.05):
        parts.append(box('flange', (-202.35, y, 54), (-185, y+2, 136), black))
    parts.append(box('rear_header', (-171, 76, 16.05), (-163, 84, 20), black, .6))
    for i, m in enumerate((black, mat('lead', (.56, .092, .045)))):
        parts.append(wire('rear_lead', [(-187, 13, 66+i*2), (-173, 25, 57+i*2), (-169, 53, 32+i*2),
                                       (-173, 69, 25+i*2), (-167, 79+i*2, 20)], .92, m, 4))


def electronics(parts, black, zinc, blue, cans):
    """Low-profile parts only in the corridors used by the gripper."""
    ceramic = mat('graphite', (.18, .18, .19), .68)
    brass = mat('pads', (.72, .56, .32), .25, .67)
    # Expansion slots have two rows of contacts and a key.
    strip = Image.new('RGB', (480, 12), '#231f17')
    d = ImageDraw.Draw(strip)
    for j in range(60):
        d.rectangle((j*8, 0, j*8+3, 11), '#b59756')
    m = printed('slot_contact', strip, .39, .6)
    for i, (y, end, color) in enumerate([(-141.5, -112, blue), (-114.5, -112, black), (-86.5, -135, black)]):
        body = box(f'pcie_{i}', (-180, y-3.5, 16.01), (end, y+3.5, 25), color, .42)
        for a, b in [(-178, -165), (-163, end-2)]:
            K.cut(body, box('keyway', (a, y-1.1, 18), (b, y+1.1, 28), color))
        parts.append(body)
        for s in [-1, 1]:
            v = y+s*.89
            parts.append(face(box('springs', (-162.9, v-.15, 18.1), (end-2.1, v+.15, 23.6), m),
                              m, (-163, 18), (-103, 24), (0, 2)))
    for x, y in [(-191, 6), (-188, -152), (-182, 86), (46, 85), (44, -149), (-38, -20)]:
        parts.append(screw(x, y, 16.01))
    # Cylindrical electrolytics with contrasting sleeves and vent scores.
    im = Image.new('RGB', (64, 64), '#c4c6c4')
    d = ImageDraw.Draw(im)
    for ang in (0, 2*pi/3, 4*pi/3):
        d.line((32, 32, 32+28*cos(ang), 32+28*sin(ang)), '#74797a', 3)
    d.arc((2, 2, 61, 61), 120, 240, '#334959', width=8)
    top = printed('can', im, .4, .65)
    navy = mat('sleeve', (.085, .155, .226), .42)
    for i, can in enumerate(cans):
        x, y = np.mean([v.co[:2] for v in can.data.vertices], axis=0)*1000
        can.data.materials[0] = navy if i % 3 else black
        K.paint(can, top, lambda c, n: n.z > .99)
        K.fit_uv(can, ((x-3.5)*.001, (y-3.5)*.001), ((x+3.5)*.001, (y+3.5)*.001))
        parts.append(can)
    extra = [(-178, y) for y in range(32, 58, 10)]+[(x, 59) for x in range(-82, -47, 10)]
    for i, (x, y) in enumerate(extra):
        can = spin('cap', x, y, [(0, 16.01), (3.5, 16.01), (3.5, 24.6), (3.1, 25), (0, 25)],
                   navy if i % 3 else black, 12)
        K.paint(can, top, lambda c, n: n.z > .99)
        K.fit_uv(can, ((x-3.2)*.001, (y-3.2)*.001), ((x+3.2)*.001, (y+3.2)*.001))
        parts.append(can)
    y = 58
    parts.append(box('choke', (-168, y-5, 16.01), (-158, y+5, 24), ceramic, 1))
    for y in (5, 19, 33, 47):
        parts.append(box('regulator', (-36, y-5, 16.05), (-28, y+5, 18.5), ceramic, .28))
        for x in (-37, -27):
            parts.append(K.group('terminals', [box('term', (x-.95, y+j-.33, 16.05),
                                                        (x+.95, y+j+.33, 17.5), zinc) for j in range(-3, 4, 2)]))
    for x, y, w in [(-172, -70, 10), (-143, -70, 11), (-118, -48, 13), (-96, -136, 8),
                    (14, -138, 8), (-19, -137, 22)]:
        a = w/2
        parts.append(box('ic', (x-a, y-a, 16.05), (x+a, y+a, 18.3), black, .23))
        for s in (-1, 1):
            b = x+s*(a+.8)
            parts.append(K.group('legs', [box('pin', (b-.75, v-.23, 16.02), (b+.75, v+.23, 17.3), zinc)
                                          for v in np.arange(y-a+1, y+a-.8, 1.25)]))
    # Back-panel connector stack and internal header.
    for y, h in [(73, 27), (52, 21), (30, 18), (-14, 18), (-36, 27)]:
        parts.append(box('io', (-202.4, y-8, 16.05), (-184, y+8, 16+h), zinc, .6))
        parts.append(box('insulator', (-183.9, y-6, 18), (-183, y+6, 14+h), black))
    parts.append(box('header', (-179, -60, 16.05), (-155, -54, 18.6), black))
    parts.append(K.group('pins', [box('p', (x, y, 18.65), (x+.65, y+.65, 23), brass)
                                  for x in np.arange(-177.5, -155, 2.54) for y in (-58.6, -56.06)]))


def supply(parts, zinc, black):
    # Lapped sheet enclosure. The narrow grating faces the CPU.
    parts += [box('transformer', (-200.3, 107, 7), (-63.7, 161, 145), black, 1.8),
              box('psu_lid', (-202, 96, 146.2), (-62, 162.6, 148), zinc, .7),
              box('psu_return', (-202, 96, 142.7), (-62, 97.4, 146.15), zinc, .25)]
    for x in (-202, -63.55):
        parts.append(box('psu_end', (x, 96, 6.2), (x+1.55, 162.6, 146.15), zinc, .6))
    vent = box('psu_face', (-200.4, 96, 6.2), (-63.6, 97.4, 142.65), zinc)
    for z in range(41, 136, 8):
        for x in (-192, -153, -114):
            start = x+10 if x == -153 and z in (49, 57) else x
            K.cut(vent, box('slot', (start, 94, z), (x+34, 100, z+4.6), zinc))
    K.cut(vent, K.move(spin('passage', 0, 0, [(0, 0), (3.2, 0), (3.2, 6), (0, 6)], zinc),
                       (-.15, .10, .052), (90, 0, 0)))
    parts.append(vent)
    for x in (-196, -69):
        for y in (102, 156):
            parts.append(screw(x, y, 148.01))
    for x in (-80, -89):
        parts.append(round_box('psu_stamp', (x, 108, 148.01), (x+5, 150, 149), 2, zinc))
    parts.append(K.move(spin('grommet', 0, 0, [(3.2, 0), (5, 0), (5, 2), (3.2, 2)], black),
                        (-.15, .096, .052), (90, 0, 0)))
    terminal = box('atx_plug', (-156, 71, 16.01), (-144, 81, 18.4), black, .5)
    parts.append(K.cut(terminal, box('entry', (-153, 73, 15), (-147, 79, 20), black)))


def cage(parts, zinc, black, blue):
    """Optical drive, slotted retention frame and moulded blue release slider."""
    parts += [box('drive', (113, 15, 10), (171, 159, 139), black, 2),
              box('drive_shell', (110.8, 14, 94), (170, 160, 138), zinc, 1)]
    for z in [37, 89, 132]:
        parts.append(box('fold', (109, 12, z), (172, 162, z+1.4), zinc, .5))
    for y in (12, 160.5):
        parts.append(box('cage_wall', (109, y, 6.2), (171, y+1.4, 149), zinc, .4))
    end = box('cage_rear', (109, 13.5, 7), (110.5, 160.4, 149), zinc)
    for y in [19, 55, 91, 127]:
        for z in [15, 49, 103]:
            K.cut(end, box('cut', (107, y, z), (113, y+27, z+19), zinc))
    parts.append(end)
    cover = box('bridge', (109, 12, 149.05), (171, 162.6, 150.5), zinc, .4)
    for y in (20, 45, 70, 95, 120, 145):
        K.cut(cover, round_box('opening', (147, y, 148), (165, y+8, 152), 2.3, zinc))
    for y in (22, 97, 115, 139):
        K.cut(cover, box('window', (115, y, 148), (137, y+10, 152), zinc))
    parts.append(cover)
    for y in (18, 154):
        parts.append(screw(141, y, 150.51))
    for y in (35, 60, 85, 110, 135):
        parts.append(round_box('stamping', (145, y, 150.55), (168, y+4.5, 151.85), 2, zinc))
    for x in [110, 138]:
        parts.append(box('track', (x, 34, 150.55), (x+3.5, 129, 152.8), zinc, .4))
    slide = box('release', (111, 38, 152.85), (143, 123, 156), blue, 1)
    for y in (46, 95):
        K.cut(slide, round_box('cut', (120, y, 151), (133, y+16, 157), 1.9, blue))
    parts.append(slide)
    for y in range(68, 89, 3):
        parts.append(box('thumb_rib', (112, y, 156.04), (141, y+1.5, 157.5), blue, .38))
    for y in (40, 118):
        parts.append(box('lip', (113, y, 156.04), (141, y+2, 158.1), blue, .55))
    parts.append(box('retainer', (147, 61, 151.9), (161, 83, 155), mat('tab', (.96, .82, .09), .39), 1))
    # Embossed carrier around the hard disk, below the path of the disk plug.
    for y in (-122, -7):
        parts.append(box('drive_rail', (80, y, 6.2), (171, y+3, 56), blue, 1))
    for x in (83, 166):
        for y in (-110, -17):
            parts.append(screw(x, y, 55.01, 2.7))
    # Black perforated cradle with bright turned edges and a blue slide lock.
    carrier = box('carrier', (85, -113, 57), (159, -14, 58.8), black, .6)
    for x in (92, 108, 124, 140):
        for y in (-66, -51, -36):
            K.cut(carrier, round_box('punch', (x, y, 56), (x+11, y+8, 60), 2, black))
    parts.append(carrier)
    for y in (-112, -77, -16):
        parts.append(box('turned_edge', (85, y, 55.4), (159, y+1.6, 61.5), zinc, .35))
    for x in (88, 143):
        parts.append(box('guide', (x, -108, 58.85), (x+10, -80, 60), black, .4))
    parts.append(box('slide_lock', (89, -105, 60.05), (115, -82, 62.25), blue, .96))
    for x in range(91, 105, 3):
        parts.append(box('rib', (x, -104, 62.3), (x+1.5, -83, 63.3), blue, .26))
    for y in (-116, -13):
        parts.append(box('drive_seam', (90, y, 55.01), (164, y+1.5, 55.6), black, .22))
    for y in (-111, -74, -36):
        parts.append(box('carrier_ear', (159, y, 55.36), (171, y+18, 56.8), zinc, .5))
        parts.append(screw(165, y+9, 56.84))


def harness(parts, black):
    """Coloured cores following the two original fixed leads, clear of the flexible SATA cable."""
    red = mat('wire_red', (.55, .073, .044), .46)
    yellow = mat('wire_yellow', (.95, .67, .064), .37)
    orange = mat('wire_orange', (.76, .28, .08), .4)
    for i, m in enumerate([red, yellow, black, orange]):
        y = 4*i
        parts.append(wire('disk_wire', [(67, -108+y, 35), (64, -105+y, 31), (61, -92+y, 20),
                                       (59, -60+y, 11), (59, 50+y, 11), (61, 95+y, 27),
                                       (40, 111+y, 71+y), (-20, 120+y, 100+y), (-61.95, 124+y, 105+y)], 1.32, m, 3))
    for i, m in enumerate([black, yellow, black, red, orange]):
        p = i*2.75
        parts.append(wire('cpu_wire', [(24+i%3*3, 62+i//3*3, 30.1), (24+p/2, 64, 49),
                                      (12+p, 87, 70+p), (-31, 112+p, 83+p), (-61.95, 117+p, 87+p)], 1.15, m, 3))
    for z in (92, 110):
        parts.append(box('loom_collar', (-61.98, 114+(z-92)*.45, z-7), (-57, 133+(z-92)*.45, z+7), black, 1))



def rolled_steel():
    """Fine directional marks and mottling in the zinc coating."""
    r = np.random.default_rng(17)
    patch = Image.fromarray(r.integers(0, 16, (32, 32), dtype=np.uint8)).resize((512, 512), Image.Resampling.BILINEAR)
    grain = r.normal(0, 3, (512, 512))+r.normal(0, 1.5, (512, 1))+np.asarray(patch)
    return printed('galvanized', Image.fromarray((grain[..., None]+[168, 174, 182]).astype('uint8')), .42, .56)


def rail_finish(ob, back=False):
    # Spot welds and contact wear, printed on the unmodified rails.
    im = Image.new('RGB', (1600, 60), '#b9bec2' if back else '#2f3036')
    d = ImageDraw.Draw(im)
    r = Random(61)
    if not back:
        d.rectangle((0, 14, 1600, 46), '#959ca3')
    for y in (3, 39, 56):
        d.line((0, y, 1600, y), '#686c71', 2)
    for x in range(48, 1590, 150):
        d.ellipse((x-10, 18, x+10, 38), '#8d959e', '#d2d4d5', 2)
        d.ellipse((x-6, 22, x+6, 34), '#bcbec1')
        for _ in range(6):
            u, y = r.randrange(x-25, x+65), r.randrange(6, 48)
            d.line((u, y, u+r.randrange(3, 21), y+1), '#c3c5c5')
    m = printed('rear' if back else 'trim', im, .4, .48, 4)
    K.paint(ob, m, lambda c, n: n.z > .99)
    if back:
        K.fit_uv(ob, (-.1628, -.2175), (.1628, -.203), (1, 0))
    else:
        y = min(v.co.y for v in ob.data.vertices)
        K.fit_uv(ob, (-.2175, y), (.1898, y+.012))


def stampings(parts, zinc, black):
    # Rear expansion slot blanks and the brackets on the inside of the case,
    # below the folded edges of the removable panel.
    for y in (-142, -119, -96, -73):
        strip = box('slot_plate', (-200, y-9, 27), (-198.8, y+9, 137), zinc, .42)
        for z in (37, 66, 95):
            K.cut(strip, box('vent', (-201, y-3, z), (-198, y+3, z+22), zinc))
        parts += [strip, box('backing', (-202.45, y-9, 27), (-201.6, y+9, 137), black),
                  box('fold', (-202.4, y-9, 137.1), (-192, y+9, 138.4), zinc, .4), screw(-196, y, 138.45)]
    for x in (-176, -116, 112):
        parts.append(box('rib', (x, -162.95, 32), (x+9, -160.7, 118), zinc, .8))
    # Punched channel along the upright inner rail. Leave the cable crossing open.
    for start, count in [(-195, 4), (84, 4)]:
        channel = box('channel', (start, -158, 129), (start+count*21, -156.7, 148), zinc, .4)
        for i in range(count):
            x = start+21*i
            K.cut(channel, box('punch', (x+3, -159, 133), (x+17, -156, 144), zinc))
        parts += [channel, box('return', (start, -162.95, 148.05), (start+count*21, -156.7, 149.15), zinc),
                  box('return', (start, -162.95, 127.85), (start+count*21, -156.7, 128.95), zinc)]
    # Retainer and bundles crossing the gap behind the drive.
    for y in (101, 150):
        parts.append(box('brace', (80, y, 6.1), (108.9, y+2, 116), zinc, .65))
    shelf = box('tray', (79, 99, 116.05), (108.9, 154, 117.6), zinc)
    for y in (103, 120, 137):
        K.cut(shelf, round_box('window', (84, y, 115), (103, y+11, 119), 2, zinc))
    parts.append(shelf)
    # Insulated cable anchors on the chassis floor.
    for y in (8, 68):
        parts += [box('anchor', (56, y, 6.1), (57.3, y+7, 16), black),
                  box('anchor', (67, y, 6.1), (68.3, y+7, 16), black),
                  box('tie', (56, y, 16.04), (68.3, y+7, 17.45), black, .46)]


@model
def desktop():
    original, joints = coffee_and_tools.open_computer()
    zinc = rolled_steel()
    black = mat('nylon', (.081, .086, .104), .45)
    blue = mat('abs', (.16, .44, .77), .39)
    parts = []
    for ob in original:
        name = ob.name
        if name.startswith(('cooler', 'can_', 'card_slot_', 'bay')) or name in {
                'supply', 'fan_blades', 'fan_ring', 'fan_hub', 'chip_big'}:
            continue
        if name == 'main_board':
            face(ob, board_print(), (-200, -160), (55, 92))
        elif name == 'supply_label':
            face(ob, sticker('supply'), (-190, 104), (-100, 150))
        elif name == 'disk_label':
            face(ob, sticker('disk'), (91, -110), (160, -20))
        elif name in {'floor', 'front_inside', 'ledge', 'back_wall', 'rim_0', 'rim_1'}:
            ob.data.materials[0] = zinc
            if name.startswith('rim_') or name == 'back_wall':
                rail_finish(ob, name == 'back_wall')
        elif name in {'side_0', 'side_1', 'front'}:
            ob.data.materials[0] = mat('case', (.089, .088, .102), .5, .31)
            if name.startswith('side_'):
                side = 1 if name == 'side_0' else -1
                K.paint(ob, zinc, lambda c, n: n.y*side > .99)
        elif name == 'disk_foot':
            ob.data.materials[0] = black
        parts.append(ob)
    stampings(parts, zinc, black)
    by_name = {ob.name: ob for ob in original}
    fan(parts, black, zinc, by_name['cooler_fan'], by_name['fan_ring'], by_name['fan_hub'])
    electronics(parts, black, zinc, blue, [by_name[f'can_{i}'] for i in range(10)])
    supply(parts, zinc, black)
    cage(parts, zinc, black, blue)
    harness(parts, black)
    return parts, joints


@model
def desktop_bin():
    import bmesh
    tray = coffee_and_tools.red_bin()[0]
    # Subdivide only the outer lip. Keep the entire bottom and inside as built.
    bm = bmesh.new()
    bm.from_mesh(tray.data)
    chord = 2*.006*sin(pi/16)
    edges = [e for e in bm.edges if min(v.co.z for v in e.verts) > .01899
             and abs(e.calc_length()-chord) < 1e-7]
    assert len(edges) == 16
    for edge in edges:
        side = min(edge.link_faces, key=lambda f: f.normal.z)
        normal = side.normal.copy()
        ends = list(edge.verts)
        base = [next(w for w in side.verts if w.co.z == 0 and w.co.xy == v.co.xy) for v in ends]
        # A true 6 mm arc would add .115 mm. Limit its rise to .095 mm.
        _, mid = bmesh.utils.edge_split(edge, ends[0], .5)
        for end, foot in zip(ends, base):
            half = bm.edges.get((end, mid))
            _, quarter = bmesh.utils.edge_split(half, end, .5)
            quarter.co += normal*.00007125
            for v in (quarter, mid):
                f = next(f for f in foot.link_faces if v in f.verts)
                bmesh.utils.face_split(f, foot, v)
        mid.co += normal*.000095
    bm.to_mesh(tray.data)
    bm.free()
    im = Image.new('RGB', (680, 480), '#c60e2d')
    d = ImageDraw.Draw(im)
    d.rounded_rectangle((20, 20, 660, 460), 15, outline='#b90922', width=4)
    for x in (43, 637):
        for y in (43, 437):
            d.ellipse((x-12, y-12, x+12, y+12), outline='#a8091d', width=2)
    ink(d, 70, 407, 'PP   05', 17, '#99091e')
    face(tray, printed('tray', im, .33, grain=1.8), (-85, -60), (85, 60))
    return [tray]


def textile(name, base, amplitude):
    y, x = np.mgrid[:256, :256]
    noise = np.random.default_rng(1).normal(0, 1, x.shape)
    v = (np.sin(x*pi/2)*np.cos(y*pi/3)+.65*noise)*amplitude
    return printed(name, Image.fromarray(np.clip(base+v[..., None], 0, 255).astype('uint8')), .91)


def glove(parts):
    """Knitted cuff, rubber-dipped work glove lying flat with fingers splayed."""
    knit = textile('jersey', [77, 76, 87], 9)
    rubber = textile('dip', [34, 33, 40], 5)
    seam = mat('binding', (.14, .13, .15), .82)

    def ring(x, y, z, w, h, a=0):
        return mm([(x-w*cos(t)*sin(a), y+w*cos(t)*cos(a), z+h*sin(t)) for t in np.arange(12)*pi/6])

    def layer(name, rows, material):
        ob = K.loft(name, [ring(*row) for row in rows], material)
        parts.append(K.box_uv(K.move(ob, (-.697, -.314, 0), (0, 0, 18)), .108))

    layer('hem', [(0, 0, 6, 41, 5), (3, 0, 6, 43, 5.9), (7, 0, 6, 42, 5.4)], seam)
    layer('cuff', [(5, 0, 5.8, 41, 5), (21, 1, 5, 39, 4.8), (35, 0, 6, 37, 5.7),
                   (43, 1, 6.3, 39, 6.1), (53, 2, 7, 38, 6.8)], knit)
    layer('palm', [(42, 1, 7, 38, 6.8), (60, 1, 7.5, 39, 7.4), (90, 0, 8, 46, 7.9),
                   (110, 0, 7.5, 47, 7.4), (124, 0, 7, 45, 6.9), (132, 0, 7, 35, 6.3)], rubber)
    for k, (y, reach, spread) in enumerate([(-33, 73, -13), (-11, 83, -3), (11, 77, 8), (33, 60, 17)]):
        length = 118+reach
        layer(f'finger_{k}', [(116, y, 6, 12, 5.5), (132, y+spread*.16, 6.5, 11, 6.3),
                              (143, y+spread*.36, 6.3, 10, 5.7), (147, y+spread*.43, 6.3, 10.4, 6.2),
                              (length-25, y+spread*.65, 7, 10.3, 6.5), (length-11, y+spread, 6, 9.4, 5.9),
                              (length-6, y+spread+.6, 5.7, 8.3, 5.6), (length-2, y+spread+1, 5.5, 5.8, 4.7),
                              (length, y+spread+1, 5, 3, 2.8), (length+.65, y+spread+1, 5, .8, .8)], rubber)
    layer('thumb', [(63, -23, 6, 16, 5.5, -.37), (82, -41, 8, 15, 7.9, -.91),
                    (98, -60, 8.1, 13, 8, -.85), (117, -75, 7.5, 11, 7.4, -.49),
                    (126, -79, 7, 8, 6, -.38), (130, -80, 7, 3, 3, -.35)], rubber)


def tools(parts, dark):
    steel = mat('tool_steel', (.64, .65, .67), .25, .86)
    teal = mat('tool_grip', (.047, .34, .30), .44)
    origin = (-.498, -.361, .0102)
    for name, m, profile in [('end', dark, [(0, 0), (7, 0), (10, 4), (10, 9), (0, 9)]),
                             ('grip', teal, [(0, 9.1), (9.8, 9.1), (9, 32), (7.4, 50), (9.4, 60),
                                             (9.4, 64), (7.2, 66), (0, 66)]),
                             ('neck', dark, [(0, 66.1), (5, 66.1), (4, 70), (0, 70)]),
                             ('shaft', steel, [(0, 70.1), (2, 70.1), (2, 141), (1.2, 145), (0, 145)])]:
        ob = spin(name, 0, 0, profile, m, 24)
        K.move(ob, rot=(-90.87, 0, 0))
        parts.append(K.move(ob, origin, (0, 0, -11)))
    for s in (-1, 1):
        parts.append(K.move(box('grip_inset', (s*5-1, 13, 5.4), (s*5+1, 47, 8.2), dark, .9), origin, (0, 0, -11)))
    # Folded cleaning cloth at the left edge of the workbench.
    cloth = textile('cloth', [157, 167, 189], 16)
    for i in range(3):
        ply = box('cloth', (-69, -43, .05), (69, 43, 3.85), cloth, 1.8)
        parts.append(K.box_uv(K.move(ply, (-.811+i*.001, -.323, .00385*i), (0, 0, -6+i)), .126))


def peripherals(parts, dark):
    glass = mat('screen', (.054, .059, .079), .21, .2)
    satin = mat('stand', (.126, .131, .147), .36)
    # LCD tilted towards the person at the bench.
    foot = [.468, .292, 0]
    def mount(ob):
        parts.append(K.move(ob, foot, (0, 0, -27)))
    mount(box('monitor_base', (-108, -83, .05), (108, 90, 15), dark, 5))
    mount(box('column', (-29, 14, 15.1), (29, 54, 214), satin, 6))
    mount(box('monitor_housing', (-226, -9, 109), (226, 14, 384), dark, 5))
    mount(box('bezel', (-224, -13, 111), (224, -9.1, 382), satin, 1.8))
    mount(box('lcd', (-214, -13.9, 132), (214, -13.1, 373), glass))
    for x in range(144, 211, 15):
        mount(box('control', (x, -14, 116), (x+9, -13.1, 119), dark, .35))
    mount(box('led', (207, -14, 122), (210, -13.1, 124), mat('led', (.81, .38, .07))))
    for i in range(2):
        parts.append(wire('monitor_cord', [(480+i*6, 320, 160), (493+i*6, 335, 68), (510+i*6, 370, 24),
                                           (530+i*6, 405, 5), (595+i*6, 452, 3), (620+i*6, 481, 3),
                                           (625+i*6, 501, 3), (627+i*6, 516, -16), (626+i*6, 529, -64),
                                           (618+i*6, 536, -180), (604+i*6, 540, -652)], 2.9, dark, 4))

    def mouse_ring(z, width, length, cy):
        return mm([(x, y, z) for x, y in K.oval(0, cy, width, length, length*.93, 2.35, 24)])
    base = (.385, -.055, 0)
    for name, m, seq in [('mouse_bottom', dark, [(.08, 26, 46, 0), (5, 31, 54, 0), (13, 31.4, 55, 0)]),
                         ('mouse_shell', satin, [(13.4, 31, 55, 0), (20, 30, 53, -1), (29, 26, 43, -6),
                                                 (35, 18, 29, -15), (37, 9, 16, -17)])]:
        parts.append(K.move(K.loft(name, [mouse_ring(*ring) for ring in seq], m), base, (0, 0, 14)))
    for s in (-1, 1):
        key = box('key', (-11, -18, -2.3), (11, 18, 2.3), dark, 2)
        K.move(key, (s*.0117, .022, .029), (-13, 0, -s*4))
        parts.append(K.move(key, base, (0, 0, 14)))
    wheel = spin('scroll', 0, 0, [(0, -3), (8, -3), (8, 3), (0, 3)], dark, 16)
    parts.append(K.move(K.move(wheel, (0, .022, .029), (0, 90, 0)), base, (0, 0, 14)))
    parts.append(wire('mouse_lead', [(372, -6, 12), (367, 17, 5), (350, 40, 1.65), (332, 112, 1.65),
                                     (301, 133, 1.65), (258, 119, 1.65)], 1.55, dark, 5))
    for x, end, w, h, m in [(0, 22, 8, 7, dark), (-13, -.1, 6, 4.6, mat('usb', (.61, .6, .58), .34, .76))]:
        parts.append(K.move(box('usb', (x, -w, .08), (end, w, .08+h), m, .55), (.238, .112, 0), (0, 0, 19)))


@model
def desktop_bench():
    parts = stool_and_tools.stool_assembly_table((1.6, .9), .72)
    im = Image.new('RGB', (1600, 900), '#c5c6cc')
    d = ImageDraw.Draw(im)
    d.rectangle((19, 19, 68, 40), '#ecede8')
    barcode(d, 23, 22, 40, 9)
    ink(d, 23, 32, 'INV   0422-06', 6)
    face(parts[0], printed('melamine', im, .41, grain=1.6), (-800, -450), (800, 450))
    # Desk model has its own origin, the accessories are laid out in task coordinates.
    other = []
    dark = mat('peripherals', (.075, .078, .091), .46)
    glove(other)
    tools(other, dark)
    peripherals(other, dark)
    return parts+[K.move(ob, (.12, -.05, 0)) for ob in other]


@model
def desktop_lab():
    from models.doors import loft
    parts = loft(x0=-2.2, x1=2., y0=-2.4, y1=.75, floor='grey', back='white', left='white')
    rug = textile('carpet', [74, 80, 90], 30)
    light = K.material('desktop_light', (1., .985, 1.), .5, emit=22)
    for ob in parts:
        if ob.name == 'floor':
            ob.data.materials[0] = rug
            K.box_uv(ob, .68)
        elif ob.name.startswith('tube_'):
            ob.data.materials[0] = light
    return parts
