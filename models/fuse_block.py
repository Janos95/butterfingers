"""Models: six blade fuses and the block they plug into. Metres.
Seen in Unitree G1_Dex1_Insert_Electronic_Components (Apache-2.0), wrist pictures at 8 and 170 s. The fuse is a usual ATO blade fuse (19.1 wide, 5.1 thick, tabs 5.2 x .65), the block is measured against it."""
from models import kit as K

PITCH, TAB, FLOOR = .015, .00485, .022                      # rows along y; the tabs' middles at +-TAB; the floor of the pockets, on which a fuse stands when it is all the way in
THROAT = .0180                                              # where the contacts are narrowest


def fuse(name, rgb, at=(0, 0, 0)):
    tin = K.material('tin', (.66, .67, .64), .32, .7)
    body = K.material(f'fuse{name}', rgb, .25, clear=.55)
    low = K.box(f'low{name}', (-.0086, -.0021, 0), (.0086, .0021, .0076), body, .0004, 1)
    cap = K.extrude(f'cap{name}', K.subdivide(K.rounded_rect((-.00255, .0075), (.00255, .0119), .0005, 2), .0008), -.00955, .00955, body, axes='yzx')          # many corners round its ends: jaws that cover only a part of them still find several
    parts = [low, cap]
    for i, x in enumerate((-TAB, TAB)):
        parts.append(K.extrude(f'tab{name}{i}',
                               [(-.000325, .0003), (-.000325, -.0056), (0., -.0066), (.000325, -.0056), (.000325, .0003)],
                               x-.0026, x+.0026, tin, axes='yzx'))
    return [K.move(p, at) for p in parts]


@K.model
def blade_fuse(rgb):
    """Origin at the middle of the body's lower face, tabs towards -z, the wide side along x."""
    return fuse('', rgb)


@K.model
def fuse_block(full=()):
    """Origin under its middle. STAND-IN for the bending contact arms: in every slot one side is a stiff strip, the other a stiff strip on a spring (slides springN) that gives way for both sides.
    full: colours of the fuses that sit in the first slots already, as parts of the block."""
    black = K.material('block', (.030, .033, .037), .42)
    tin = K.material('terminal', (.62, .55, .42), .35, .8)
    hole = K.material('hole', (.012, .012, .013), .7)
    top = K.box('top', (-.0125, -.0465, .0105), (.0125, .0465, FLOOR), black, .0008, 2)
    cuts = []
    for i in range(6):
        y = (i-2.5)*PITCH
        for x in (-TAB, TAB):
            cuts += [K.box('c', (x-.0036, y-.0033, .009), (x+.0036, y+.0033, FLOOR-.0015), hole),
                     K.box('s', (x-.00318, y-.00065, .015), (x+.00318, y+.00135, FLOOR+.001), black)]
    for c in cuts:
        top = K.cut(top, c)
    parts = [top, K.box('base', (-.018, -.0465, 0), (.018, .0465, .0104), black, .0008, 2)]
    for i in range(6):                                      # the collars round the pockets
        y = (i-2.5)*PITCH
        for s in (-1, 1):
            parts += [K.box(f'end{i}{s}', (min(s*.00917, s*.0118), y-.0042, FLOOR), (max(s*.00917, s*.0118), y+.0042, FLOOR+.0035), black),
                      K.box(f'side{i}{s}', (-.0089, y+min(s*.00267, s*.0042), FLOOR), (.0089, y+max(s*.00267, s*.0042), FLOOR+.0035), black),
                      K.box(f'lug{i}{s}', (min(s*.0127, s*.0172), y-.0004, .0105), (max(s*.0127, s*.0172), y+.0004, .0165), tin)]
    move = {}                                               # The play is a guess and kept over 1 mm from wall to wall: below that the engine steps ten times finer (TIGHT in engine/cuda/physics.cu)
    for i in range(6):                  # the contacts: .19 mm open without a blade, .65 with one
        y = (i-2.5)*PITCH
        still = [(-.0029, .0152), (-.00065, .0152), (-.000330, .0164), (-.000325, THROAT), (-.00065, .0203), (-.0029, .0203)]
        lead = [(.0029, .0203), (.00055, .0203), (-.000125, THROAT+.0002), (-.000135, THROAT-.0001), (-.00010, THROAT-.0007), (.00055, .0152), (.0029, .0152)]
        for k, x in enumerate((-TAB, TAB)):
            if i < len(full):
                break
            parts.append(K.extrude(f'strip{i}{k}', [(y+a, z) for a, z in still], x-.0024, x+.0024, tin, axes='yzx'))
        if i < len(full):
            parts += fuse(f'_{i}', full[i], (0, y, FLOOR))
            continue
        parts.append(K.group(f'spring{i}', [K.extrude('m', [(y+a, z) for a, z in lead], x-.0024, x+.0024, tin, axes='yzx') for x in (-TAB, TAB)]))
        move[f'spring{i}'] = dict(joint='slide', axis=[0, 1, 0], limits=[0, .0008])
    for s in (-1, 1):                                       # the ears with the screw holes
        ear = K.extrude(f'ear{s}', K.rounded_rect((-.008, min(s*.0466, s*.0575)), (.008, max(s*.0466, s*.0575)), .003, 5), 0, .003, black)
        parts.append(K.cut(ear, K.extrude('h', [(p, q+s*.0525) for p, q in K.circle(.0021, 20)], -.001, .004, hole)))
    return parts, move


@K.model
def yellow_mat():
    return [K.box('mat', (-.366, -.215, -.003), (.366, .215, 0), K.material('yellow', (.84, .65, .052)), .001),
            K.box('table', (-.6, -.23, -.038), (.6, .54, -.0031), K.material('grey', (.62, .63, .60)), .005)]
