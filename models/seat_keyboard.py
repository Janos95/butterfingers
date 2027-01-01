"""ECS-style notebook in service, dimensions in mm."""
from models import kit as K


def box(name, lo, hi, material, radius=0):
    return K.box(name, [v*.001 for v in lo], [v*.001 for v in hi], material, radius*.001, 1)


def metal():
    return K.material('shield', (.67, .69, .71), .36, .55)


def dark():
    return K.material('graphite', (.14, .145, .16), .42)


@K.model
def keyboard_insert():
    shell = dark()
    key = K.material('keycaps', (.22, .23, .25), .45)
    parts = [box('back', (-143,-55,0), (143,55,1), metal(), .3),
             box('frame', (-143,-55,1), (143,55,4), shell, .4)]
    rows = [[1]*15, [1]*13+[2], [1.5]+[1]*12+[1.5], [1.8]+[1]*11+[2.2],
            [2.3]+[1]*10+[2.7], [1.3,1,1.2,6,1.2,1.3,1,1,1]]
    keys = []
    for j, widths in enumerate(rows):
        x, y = -141, 45-18*j
        for n in widths:
            keys.append(box('cap', (x+.7,y-8.3,4), (x+18.8*n-.7,y+8.3,8), key, .85))
            x += 18.8*n
    parts.append(K.group('keys',keys))
    parts += [box('label', (28,-28,-.09), (92,-5,0), K.material('paper_label', (.9,.91,.9))),
              box('barcode', (35,-24,-.16), (82,-19,-.09), shell)]
    return parts


@K.model
def keyboard_tail():
    blue = K.material('polyimide_stiffener', (.11,.39,.76))
    return [box('tongue', (-14,-9,0), (14,10,1.5), blue, .2),
            box('rib', (-14,7,1.5), (14,9.8,3), blue, .12),
            box('contacts', (-13,-7,1.5), (13,-2,1.6), K.material('pads', (.91,.68,.22), .3,.6))]


@K.model
def keyboard_chassis():
    shell, alu = dark(), metal()
    bezel = K.material('trim', (.32,.34,.37), .4)
    ivory = K.material('socket', (.9,.89,.81))
    parts = [box('base', (-165,-155,0), (165,95,12), shell, 3),
             box('wrist', (-165,-155,12), (165,-57,30), shell, 1.3),
             box('pad_frame', (-47,-141,30), (39,-72,30.35), alu, .13),
             box('pad', (-43,-124,30.35), (35,-76,30.6), bezel, .1),
             box('rear', (-165,57,12), (165,95,30), shell, 1.4),
             box('power_strip', (-150,63,30), (150,81,30.6), bezel, .25),
             box('pcb', (-44,-57,12), (44,57,13), K.material('pcb', (.12,.32,.26))),
             box('slot', (-20,-12,13), (20,13,16), ivory, .25),
             box('stop', (-20,10.6,16), (20,13,20), ivory),
             box('lock', (-14.8,-1,20.7), (14.8,6,23.7), K.material('lock', (.88,.37,.12)), .3)]
    for s in (-1,1):
        def pair(name,x,w,y0,y1,z0,z1,mat,r=0):
            parts.append(box(name,(x*s-w/2,y0,z0),(x*s+w/2,y1,z1),mat,r))
        pair('rail',155,20,-57,57,12,30,shell,.9)
        pair('shield',94.5,101,-57,57,12,24,alu,.6)
        pair('guide',17.5,5,-12,10.6,16,20.5,ivory,.2)
        pair('hinge',127,38,82,94,30,40,bezel,1.5)
        pair('button',19.4,38,-138,-127,30.35,31,shell,.2)
        for i in range(6):
            pair('vent',90,49,30+i*3,31.3+i*3,24,24.1,bezel)
    for part in [box('lid',(-165,0,0),(165,11,227),shell,3),
                 box('display',(-150,-.6,16),(150,0,211),K.material('lcd',(.07,.081,.10),.19),.25)]:
        parts.append(K.move(part,(0,.085,.035),(-23,0,0)))
    return parts, dict(lock=dict(joint='slide',axis=[0,0,-1],limits=[0,.0031],q0=0.))


@K.model
def service_riser():
    return [box('riser',(-154,-146,0),(154,91,110),K.material('foam',(.19,.24,.29),.85),6)]
