"""Kitchen and controls from EPIC P02_129. All dimensions below in mm.

The lettering, control symbols and laminate are drawn here, not extracted
from the recording. The side and underside of the appliance are inferred.
"""
from math import pi, sin, cos, radians

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from models import kit as K


def xyz(*p):
    return tuple(x*.001 for x in p)


def put(ob, x, y, z=0, rot=(0, 0, 0)):
    return K.move(ob, xyz(x, y, z), rot)


def box(name, a, b, m, r=0, n=2):
    return K.box(name, xyz(*a), xyz(*b), m, r*.001, n)


def turn(name, p, m, n=40):
    return K.revolve(name, [xyz(*q) for q in p], m, n)


def lead(name, path, r, m, n=8, steps=3):
    return K.sweep(name, K.smooth([xyz(*p) for p in path], steps), K.circle(.001*r, n), m, up=(0, 0, 1))


def painted(name, image, rough=.35):
    path = K.TEX/f'workshop_proc_{name}.png'
    image.save(path)
    return K.material('proc_'+name, image=path, rough=rough)


def font(size):
    return ImageFont.truetype('DejaVuSans-Bold.ttf', size)


def grain(rng, n, size):
    a = np.array(Image.fromarray(rng.integers(256, size=(size, size), dtype=np.uint8)).resize((n, n), Image.Resampling.BICUBIC), float)
    return (a-a.mean())/a.std()


def digestives():
    rng = np.random.default_rng(434)
    n = 512
    y, x = (np.mgrid[:n, :n]+.5)*60/n-30
    r = np.hypot(x, y)
    crumb = grain(rng, n, 300)
    # Blisters, perforations of the press, toasted shoulder.
    v = 7*grain(rng, n, 14)+10*grain(rng, n, 82)+9*crumb
    v -= 30*(crumb > 1.28)+30*np.clip((r-23)/5, 0, 1)
    v += 16*np.exp(-((r-25.4)/.6)**2)-40*np.exp(-((r-23)/.55)**2)
    for tilt in (1, -1):
        v -= 19*np.exp(-((np.mod(.81*x+tilt*.59*y, 3.4)-1.7)/.46)**2)*(r < 22)
    for k in range(34):
        a = 2*pi*k/34
        v -= 45*np.exp(-((x-20*cos(a))**2+(y-20*sin(a))**2)/.49)
    for k in range(6):
        a = 2*pi*k/6
        v -= 52*np.exp(-((x-10*cos(a))**2+(y-10*sin(a))**2)/2.4)
    c = np.clip([227, 172, 99]+v[:, :, None]*[.72, 1, .89], 0, 255)
    return painted('crumb', Image.fromarray(c.astype('uint8')), .79)


def cap_print():
    im = Image.new('RGB', (1024, 1024), (165, 178, 196))
    d = ImageDraw.Draw(im)
    # As on the cap in clip 438, shallow moulded type and three grip marks each side.
    for dx, dy, c in [(3, 5, '#738196'), (-3, -4, '#d9e1ec'), (0, 0, '#aab8c9')]:
        d.text((512+dx, 512+dy), 'PHILIPS', fill=c, font=font(87), anchor='mm')
        for side in [-1, 1]:
            for deg in [-24, 0, 24]:
                a = radians(deg)
                d.line([(512+dx+side*r*cos(a), 512+dy+r*sin(a)) for r in (310, 472)], c, 16)
    return painted('cover', im, .32)


def key_print():
    im = Image.new('RGB', (1024, 1024), '#88959e')
    d = ImageDraw.Draw(im)
    for i, label in enumerate(['P', 'STOP', '+', 'MAX', '⏻', '−', '', '', '', '', '']):
        x, y = 128+256*(i % 4), 128+256*(i//4)
        c = '#f3f4eb'
        d.ellipse((x-108, y-108, x+108, y+108), fill='#99a6b0', outline='#acbac5', width=6)
        if i == 4:
            d.arc((x-51, y-46, x+51, y+56), 300, 240, c, 13)
            d.line((x, y-64, x, y), c, 13)
        elif label:
            d.text((x, y), label, fill=c, font=font(54 if len(label)>1 else 156), anchor='mm')
        else:  # programmes: whisk, knead, slice, chop and blend
            d.arc((x-62, y-32, x+62, y+59), 0, 180, c, 9)
            d.line((x-65, y+13, x+65, y+13), c, 7)
            if i == 6:
                for w in [12, 29]:
                    d.ellipse((x-w, y-39, x+w, y+11), outline=c, width=6)
                d.line((x, y-69, x, y-39), c, 10)
            elif i == 7:
                d.arc((x-29, y-34, x+24, y+6), 310, 245, c, 9)
                d.line((x, y-30, x, y-67), c, 10)
            elif i == 8:
                for j in (-28, 0, 28):
                    d.line((x+j-12, y-8, x+j+12, y-50), c, 12)
            elif i == 9:
                d.line((x-43, y-34, x, y-10, x, y-59), c, 11)
                d.line((x, y-10, x+43, y-34), c, 11)
            else:
                d.line((x-25, y, x-35, y-58, x+35, y-58, x+25, y), c, 10)
    return painted('controls', im, .28)


def keypad():
    trim = K.material('key_trim', (.78, .81, .82), .25)
    inset = K.material('key_border', (.21, .24, .27), .49)
    mat = K.material('membrane', (.478, .514, .54), .42)
    marks = key_print()
    parts = []
    for name, r, z, m in [('bezel', 86, 104.32, trim), ('seal', 85.1, 104.47, inset), ('membrane', 84.4, 104.64, mat)]:
        # Curve the corners into the arc and leave the entire cap seat clear.
        a = np.linspace(radians(216), radians(324), 41)
        p = [(r*cos(t), r*sin(t)) for t in a]+[(.773*r, -.559*r), (.713*r, -.565*r), (0, -.575*r), (-.713*r, -.55*r), (-.773*r, -.559*r)]
        parts.append(K.extrude(name, [xyz(*q) for q in p], .1039, z*.001, m, .00012, 1))
    for i, (x, y, r) in enumerate([(-55, -54, 5.3), (-28, -54, 7), (0, -54, 4.9), (28, -54, 7), (55, -54, 5.3),
                                   (0, -66, 4.9), (-43, -65, 4.9), (-23, -73, 5), (0, -77.8, 4.7), (23, -73, 5), (43, -65, 4.9)]):
        ring = turn('socket', [(0, 104.5), (r+1.6, 104.5), (r+1.45, 104.82), (r+.7, 105), (0, 105)], inset, 24)
        key = turn('key', [(0, 104.8), (r, 104.8), (r, 105.28), (r-.36, 105.91), (r-1, 106.2), (0, 106.42)], marks, 24)
        K.fit_uv(key, xyz(-r, -r), xyz(r, r))
        for loop in key.data.uv_layers.active.data:
            u, v = loop.uv
            loop.uv = ((u+i%4)/4, (v+3-i//4)/4)
        parts.extend([put(ring, x, y), put(key, x, y)])
    return parts


def housing(white):
    rubber = K.material('proc_rubber', (.17, .17, .18), .65)
    grey = K.material('proc_base', (.62, .66, .69), .44)
    shadow = K.material('proc_join', (.34, .37, .39), .47)
    from models.processor_and_chess import _arc
    # Two mouldings, a recessed gasket and the returned edge around the deck.
    parts = [
        turn('lower', [(0, 3), (78, 3), (83, 4), (86, 6), (88, 11), (89.2, 18), (89, 19), (0, 19)], grey, 72),
        turn('join', [(0, 18), (88.5, 18), (88.5, 21), (0, 21)], shadow, 72),
        turn('body', [(0, 19.9), (88.6, 19.9), (89.6, 20.6), (92, 33), (93.4, 47), (93.4, 51), (89, 51), (89, 70), (94, 70), (94.8, 82), (95, 100),
                      (94.9, 102.8), (94.55, 104.3), (93.8, 105.15), (92.5, 105.5), (91.4, 105.16), (90.85, 104.6),
                      (90.6, 103.8), (90.6, 101), (0, 101)], white, 96),
        turn('deck_joint', [(88, 100), (91, 100), (91, 103.4), (88, 103.4)], shadow, 80)]
    # Rear air intakes either side of the mains outlet, open to a dark liner.
    parts.append(turn('shroud', [(88,51),(89.2,51),(89.2,70),(88,70)], rubber, 64))
    for a,b in [(79,101), (143,397)]:
        parts.append(_arc('shell', 88.7, 93.6, 51, 70, a, b, white, 3))
    for a in [37,101]:
        for j in range(11):
            parts.append(_arc('vent', 89, 93.6, 51, 70, a+j*4, min(a+42,a+j*4+2.4), white, 2))
    for x, y in [(-54, -43), (-54, 43), (54, -43), (54, 43), (224, -36), (224, 46)]:
        parts.append(put(turn('pad', [(0, 0), (8, 0), (9, 1), (9, 4), (0, 4)], rubber, 16), x, y))
    # The low bridge widens around the drive under the bowl.
    bridge = K.extrude('bridge', [xyz(*p) for p in [(33,-67), (165,-65), (165,77), (33,73)]], .004, .016, white, .004, 3)
    parts.append(bridge)
    parts.append(put(turn('foot', [(0, 3), (75, 3), (79, 4), (81, 6), (81.6, 9), (81.6, 14),
                                   (80.8, 16), (78, 17.2), (0, 17.2)], white, 80), 194, 6))
    parts.append(put(turn('collar', [(0, 17), (76, 17), (76, 18), (0, 18)], grey, 80), 194, 6))
    # Mains lead, grip ribs and moulded strain relief, travelling back to the extension.
    parts.append(lead('flex', [(0, 88, 31), (0, 117, 31), (-9, 153, 17), (-49, 190, 5.1),
                               (-82, 192, 3.6), (-112, 194, 5.5), (-151, 210, 21), (-199, 214, 63), (-225, 209, 65)], 3.45, white))
    parts.extend([box('plug', (-256,182,31.8), (-201,232,60), white, 8, 3),
                  box('fuse', (-243,189,59), (-214,198,61), grey, 1),
                  box('plug_neck', (-232,199,58), (-213,219,70), white, 4)])
    relief = [(0, 91), (8, 91), (8, 98), (6, 99)]
    for i in range(5):
        relief += [(5, 99+i*3), (5, 100+i*3), (6, 100+i*3), (6, 102+i*3)]
    parts.append(put(turn('relief', relief+[(0, 114)], grey, 20), 0, 0, 31, (-90, 0, 0)))
    return parts


def laminate():
    r = np.random.default_rng(129)
    n = 1024
    coarse, mid, fine = [grain(r, n, k) for k in (113, 282, 650)]
    stain = grain(r, n, 18)
    fleck = .46*coarse+.75*mid+.5*fine
    c = np.select([fleck < -1.26, fleck < -.65, fleck < -.26, fleck < .34, fleck < 1.1],
                  [52, 93, 128, 161, 193], 219)
    c = c+fine*13+stain*5
    im = np.clip(c[:, :, None]+[5, -6, -14]+coarse[:, :, None]*[3, 1, -3], 0, 255)
    return painted('granite', Image.fromarray(im.astype('uint8')).filter(ImageFilter.GaussianBlur(.54)), .43)


def water_jug(black, white, steel):
    blue = K.material('indigo', (.09, .14, .38), .18)
    edge = K.material('cobalt', (.135, .203, .47), .23)
    tint = K.material('filtered', (.58, .65, .87), .15, clear=.79)
    # A flattened pitcher, clear with the dark filter reservoir visible inside.
    def oval(name, layers, mat):
        return K.loft(name, [[xyz(a*cos(t), y+b*sin(t), z) for t in np.arange(32)*pi/16]
                             for a, b, y, z in layers], mat)
    jug = [
        oval('jug', [(47, 72, 0, 0), (52, 77, 0, 4), (63, 92, 0, 140), (64, 98, 3, 186),
                     (61, 95, 3, 186), (60, 89, 0, 140), (49, 74, 0, 6)], tint),
        oval('hopper', [(40, 61, 0, 92), (58, 87, 0, 141), (60, 93, 3, 186)], edge),
        oval('filter_lid', [(66, 101, 3, 183), (66, 101, 3, 190), (64, 99, 3, 195), (56, 91, 3, 200), (36, 65, -3, 204)], blue),
        oval('fill_rim', [(38, 45, 8, 202), (39, 45, 8, 206), (35, 42, 8, 210), (31, 38, 8, 209),
                          (30, 37, 8, 205)], edge),
        oval('fill_door', [(28, 35, 8, 205), (28, 35, 8, 207), (21, 28, 11, 209)], blue),
        oval('pour', [(27, 24, 91, 182), (27, 24, 91, 194), (24, 23, 91, 196)], edge),
        box('timer', (-14,-84,197), (14,-51,204), steel, 3),
        box('lcd', (-11,-74,203), (11,-55,205), black, 1),
        put(turn('reset', [(0,0),(4,0),(4,1),(0,1)], edge, 12), 0,-79,204)]
    grip = K.smooth([xyz(0,y,z) for y,z in [(-69,179),(-109,175),(-129,154),(-126,86),(-104,48),(-77,44)]], 3)
    jug.append(K.sweep('jug_handle', grip, K.rounded_rect((-.014,-.009), (.014,.009), .007, 2), blue))
    return [put(q, -411, 69, 0, (0, 0, -17)) for q in jug]+[
        box('power_strip', (-518,305,0), (-259,365,32), white, 9, 3),
        box('adapter', (-402,307,31), (-343,363,72), black, 6),
        lead('power', [(-518,335,16), (-584,330,5), (-669,240,4), (-813,260,4)], 4, white),
        *[box('pin', (x-3,y-1.5,31), (x+3,y+1.5,32.25), black) for x,y in [(-460,344),(-471,326),(-449,326)]]]


def toaster(black, steel):
    brushed = K.material('satin_steel', (.59, .58, .55), .34, .77)
    dark = K.material('slot', (.061, .056, .05), .62)
    def round_block(name, layers, m):
        return K.loft(name, [[(x,y,z*.001) for x,y in K.rounded_rect(xyz(-w,-d), xyz(w,d), r*.001, 5)]
                             for w,d,r,z in layers], m)
    parts = [
        round_block('plinth', [(109,66,20,0), (118,73,22,8), (118,73,22,19)], black),
        round_block('toast', [(117,72,21,19), (121,76,23,31), (121,76,25,114), (118,73,23,141),
                              (115,70,22,148), (108,64,19,151)], brushed),
        round_block('trim', [(108,64,19,150), (108,64,19,154), (105,61,16,156)], black),
        box('slot_floor', (-90,-49,155), (90,49,157), dark),
        box('bridge_trim', (-98,-8,156), (98,8,169), steel, 3),
        box('lever_track', (119,-3,32), (122,3,127), black, 1),
        box('lift', (119,-18,112), (144,18,124), black, 5),
        put(turn('dial', [(0,0),(16,0),(16,10),(14,12),(0,12)], black, 20), 119,-34,52,(0,90,0))]
    for j in (-1,1):
        parts.append(put(box('rail', (-105,-9,154), (105,9,169), steel, 4), 0,j*51))
        parts.append(put(box('end', (-10,-45,154), (10,45,169), steel, 3), j*96,0))
        for y in (j*14, j*36):
            parts.append(put(box('rack', (-86,-1,156), (86,1,162), brushed, .8, 1), 0,y))
            for x in range(-72,80,24):
                parts.append(box('rib', (x,y-1,156), (x+1,y+1,164), steel))
    parts = [put(q, 394, 303, 0, (0,0,-4)) for q in parts]
    parts.append(lead('toast_wire', [(301,333,16),(241,382,6),(86,392,4),(-143,373,4),
                                     (-311,386,4),(-354,380,48),(-372,356,64)], 3.8, black))
    return parts


def tools(black, steel):
    # Rolled rim and open vents formed from strips of the same curved sheet.
    from models.processor_and_chess import _arc
    parts = [turn('pot', [(0,0),(52,0),(56,3),(56,40),(54,40),(54,5),(0,5)], steel, 40),
             turn('rolled_lip', [(54,115),(56,115),(56,134),(57.6,135),(57.6,138),(54,138)], steel, 40)]
    for i in range(20):
        a = i*18
        parts.append(_arc('strip', 54, 56, 40, 115, a, a+13, steel, 7))
        for z in (52, 72, 92, 112):
            parts.append(_arc('web', 54, 56, z-4, min(115,z+4), a+13, a+18, steel, 3))
    for i, (x,y,rx,ry) in enumerate([(-17,4,7,-12),(12,9,-6,9),(11,-14,14,3),(-1,23,-10,-7)]):
        items = [turn('grip', [(0,0),(8,0),(10,4),(10,148),(9,154),(0,154)], steel if i<2 else black, 14)]
        if i == 1:
            for angle in range(0, 180, 36):
                loop = [(0,143),(6,172),(23,208),(29,244),(22,265),(0,275),(-22,265),(-29,244),(-23,208),(-6,172),(0,143)]
                wire = K.sweep('whisk', K.smooth([xyz(a,0,z) for a,z in loop], 3), K.circle(.00096, 5), steel, up=(0,1,0))
                items.append(K.move(wire, rot=(0,0,angle)))
        else:
            items.append(box('stem', (-6,-2,150), (6,2,231), steel, 1, 1))
            if i == 2:
                head = K.extrude('slice', K.rounded_rect((-.034,.222), (.034,.307), .01, 3), -.002, .002, black, axes='xzy')
                items.append(head)
            elif i == 3:
                # Flat pasta fork with a comb cut into the working edge.
                comb = [(-12,217),(12,217),(32,246),(32,274)]
                for j in range(5):
                    xj = 28-12*j
                    comb.extend([(xj,278),(xj-3,278),(xj-5,254),(xj-9,254)])
                comb += [(-31,278),(-32,246)]
                items.append(K.extrude('fork', [xyz(*p) for p in comb], -.002,.002,steel, axes='xzy'))
            else:
                spoon = turn('ladle', [(0,0),(17,3),(32,12),(42,27),(43,32),(41,32),(39,27),(30,14),(16,5),(0,2)], steel, 24)
                items.append(put(spoon, 0, 20, 269, (82,0,0)))
        parts.extend(put(q,x,y,9,(rx,ry,0)) for q in items)
    return [put(q, 436, 100, 0, (0,0,29)) for q in parts]


def packet():
    # Crinkled blue sleeve with the foil torn back. Colour bands from clip 435.
    im = Image.new('RGB', (512,512), '#1455b3')
    d = ImageDraw.Draw(im)
    for y, c in [(38,'#ece2c7'), (61,'#b63832'), (71,'#edb756'), (83,'#438650'), (97,'#ece2c7'), (120,'#1246a2')]:
        d.rectangle((0,y,512,512), c)
    for x in (130,386):
        d.ellipse((x-99,161,x+99,331), '#f7eacc')
        d.ellipse((x-92,168,x+92,324), '#b72e25')
        d.text((x,228), 'Golden', '#fef9e6', font=font(39), anchor='mm')
        d.text((x,268), 'BISCUITS', '#ffdc92', font=font(24), anchor='mm')
    d.rectangle((0,437,512,447), '#f5bb46')
    sleeve = painted('sleeve', im, .23)
    foil = K.material('liner', (.82,.8,.77), .36, .65)
    rng = np.random.default_rng(431)
    angles = np.arange(32)*pi/16
    rings = []
    for r,z,noise in [(23,0,4),(32,9,2),(32,32,1),(32,92,1),(33,111,2),(36,128,12)]:
        rings.append([(r+rng.uniform(-1,1), z+rng.uniform(-noise,noise)) for a in angles])
    loops = [[xyz((r-dr)*cos(a), (r-dr)*sin(a), z) for (r,z),a in zip(row, angles)]
             for dr, rows in [(0,rings),(.65,rings[::-1])] for row in rows]
    wrapper = K.loft('sleeve', loops, sleeve)
    K.paint(wrapper, foil, lambda c,n: c.x*n.x+c.y*n.y < 0)
    uv = wrapper.data.uv_layers.new(name='UVMap').data
    for f in wrapper.data.polygons:
        for li in f.loop_indices:
            v = wrapper.data.loops[li].vertex_index
            u = (v % 32)/32
            uv[li].uv = (1 if u == 0 and f.center.y < 0 else u, wrapper.data.vertices[v].co.z/.15)
    stack = turn('contents', [(0,7),(30,7),(30,104),(29,106),(0,106)], digestives(), 32)
    K.fit_uv(stack, (-.032,-.032), (.032,.032))
    return [put(q, 595,-113,34,(0,-90,-14)) for q in (wrapper,stack)]


@K.model
def processor_counter():
    """Window-side worktop, extension, filter, two-slot toaster and utensil can."""
    black = K.material('ebonite', (.106,.105,.113), .33)
    white = K.material('sill', (.89,.883,.85), .35)
    steel = K.material('steel', (.81,.82,.815), .21, .86)
    parts = [K.box_uv(box('top', (-837,-320,-38), (836,420,0), laminate(), 4, 3), .435),
             box('cupboard', (-825,-282,-810), (830,420,-38.2), white),
             box('plinth', (-820,-232,-880), (824,410,-810), black),
             box('sill', (-837,420,-38), (836,494,58), white, 4),
             box('rebate', (-837,434,58), (836,494,79), white, 3),
             box('gasket', (-837,442,78), (836,456,82), black, 1),
             box('frame', (-837,460,78), (836,494,112), white, 2)]
    for x in range(-820,820,410):
        parts += [box('door',(x,-301,-807),(x+406,-282,-42),white,2),
                  box('pull',(x+130,-317,-90),(x+276,-310,-78),steel,3)]
        for dx in [134,266]:
            parts.append(box('post', (x+dx,-314,-89),(x+dx+8,-300,-79),steel))
    return parts+water_jug(black, white, steel)+toaster(black, steel)+tools(black, steel)+packet()+daisies()


@K.model
def processor_room():
    """Kitchen opposite the window is inferred. Floor at local z=0."""
    paint = K.material('porcelain', (.83,.815,.76), .49)
    kick = K.material('toe_kick', (.205,.18,.15), .5)
    nickel = K.material('brushed', (.72,.7,.65), .32, .76)
    # Dark tile with narrow warm grey grout, as glimpsed below the worktop.
    rng = np.random.default_rng(129)
    t = 58+grain(rng, 512, 20)*3+grain(rng,512,256)*4
    t[:4] = t[:,:4] = 110
    floor = painted('slate', Image.fromarray(np.uint8(t[:,:,None]+[6,1,-2])), .54)
    parts = [K.box_uv(box('floor', (-2200,-2600,-100), (2400,1600,0), floor), .332),
             box('wall', (-2210,-2700,0),(2410,-2600,2950),paint),
             box('left', (-2300,-2600,0),(-2200,1600,2950),paint),
             box('right', (2400,-2600,0),(2500,1600,2950),paint),
             box('back', (-2200,1600,0),(2400,1700,2950),paint),
             box('ceiling', (-2200,-2600,2950),(2400,1600,3050),paint),
             box('kick', (-1400,-2600,0),(2200,-1580,102),kick),
             box('casework', (-1400,-2600,102),(2200,-1510,861),kick),
             box('counter', (-1410,-2600,861),(2210,-1450,898),kick,5)]
    for x in range(-1400,2200,450):
        for z,h in [(105,550),(662,195)]:
            parts.append(box('drawer',(x,-1510,z),(x+445,-1489,z+h),paint,3,1))
            parts.append(box('rail',(x+136,-1469,z+h-55),(x+311,-1458,z+h-44),nickel,3,1))
            for dx in (153,282):
                parts.append(box('mount',(x+dx,-1490,z+h-54),(x+dx+10,-1469,z+h-45),nickel))
    # Cool daylight from the upper reveal and softer, warmer ceiling fill.
    daylight = K.material('daylight', (.91,.954,1.), emit=11)
    warm = K.material('kitchen_light', (1.,.935,.83), emit=10)
    parts += [box('skylight', (-652,540,2240),(652,934,2255),daylight),
              box('reveal', (-679,512,2255),(679,960,2291),paint,7),
              box('light', (-780,-980,2810),(780,-706,2830),warm),
              box('fixture', (-810,-1000,2830),(810,-686,2949),paint,5)]
    return parts


def daisies():
    """The red and orange flower mug by the cutlery pot."""
    im = Image.new('RGB', (768, 256), '#b94129')
    d = ImageDraw.Draw(im)
    d.rectangle((0,0,768,58), '#e78e42')
    for j in range(6):
        x, y = 64+128*j, 86+48*(j%2)
        d.line((x, y, x-12, 256), '#584c2d', 4)
        d.polygon([(x-7, y+89), (x-44, y+58), (x-39, y+83)], '#716532')
        for a in np.arange(14)*pi/7:
            d.line((x,y,x+56*cos(a),y+56*sin(a)), '#fff3d9', 13)
        d.ellipse((x-14,y-14,x+14,y+14), '#ffbe40')
    ivory = K.material('china', (.965,.944,.887), .19)
    body = turn('cup', [(0,0),(32,0),(34,3),(36,6),(42,94),(41,96),(39,96),(38,95),(32,9),(0,9)], ivory, 32)
    K.paint(body, painted('flower', im, .19), lambda c,n: abs(c.z-.05)<.005 and n.z<0)
    for li, u in enumerate(body.data.uv_layers.active.data):
        u.uv.y = body.data.vertices[body.data.loops[li].vertex_index].co.z/.1
    handle = lead('cup_handle', [(38,0,79),(63,0,83),(70,0,71),(58,0,41),(34,0,23)], 6, ivory, 9)
    return [put(q, 498, 9, 0, (0,0,12)) for q in [body,handle]]


def coupling():
    """Dark well below the spokes, with a polished outer ring (clip 434)."""
    im = Image.new('RGB',(512,512),'#adb8c3')
    d = ImageDraw.Draw(im)
    for r,c in [(92,'#c1cdd5'),(86,'#737f8a'),(78,'#353a40'),(71,'#222832')]:
        d.ellipse((256-r,256-r,256+r,256+r),c)
    return painted('coupling', im, .31)
