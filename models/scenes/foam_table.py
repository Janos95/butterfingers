"""The long maple table with the coloured foam blocks: DROID's WEIRD recordings e604eeed of 11 December 2023, 18:09 to 18:24. Four sims share it; its room is that of the cube towers a day later (maple_cabinet_kitchen).
A sim calls `first_places` or `last_places` for the blocks, then `scene`."""
from models.scenes.robot_views import arm, views
from engine.materials import loose

RED, BLUE, GREEN, PURPLE, YELLOW, PEACH = (.80, .20, .10), (.08, .22, .62), (.10, .66, .44), (.36, .24, .62), (.86, .84, .20), (.93, .66, .32)
# litres; EVA foam weighs about .1 kg per litre
KINDS = dict(square=.197, ring=.146, bar=.099, arch=.079, bridge=.329, roll=.0785, long_roll=.1645, triangle=.0946, wedge=.0959)
KINDS.update(ring_up=KINDS['ring'], arch_flat=KINDS['arch'], bridge_flat=KINDS['bridge'])


def block(name, kind, rgb, at, yaw=0., z=.0002):
    return dict(name=name, model=('produce_block', dict(kind=kind, rgb=tuple(rgb))), at=[at[0], at[1], z], yaw=yaw, **loose('foam', round(.1*KINDS[kind], 4)))


def bowl(name, rgb, at, beans=False, z=.0002, **size):
    return dict(name=name, model=('flat_bowl', dict(rgb=tuple(rgb), **(dict(beans=True) if beans else {}), **size)), at=[at[0], at[1], z], **loose('plastic', .17 if beans else .045))


def fast(o):
    """It could move in reality, but here it stands fast."""
    return dict({a: o[a] for a in ('name', 'model', 'at', 'yaw', 'quat') if a in o}, loose_in_life=True)


ORANGE_BOWL, BLUE_BOWL, GREEN_BOWL = (.93, .35, .01), (.05, .45, .75), (.16, .55, .16)


def scene(name, title, top, origin, yaw, things, grip, **more):
    """origin: where the kitchen's own origin lies, yaw: its turn. things: heights count from the table."""
    for o in things:
        o['at'] = [o['at'][0], o['at'][1], round(o['at'][2]+top, 5)]
    return dict(title=title, task=name, exposure=more.pop('exposure', 1.5), arm=dict(arm(), hand=('robotiq_hand', dict(grip=grip, full=True, points=.005))),
                objects=[*things, dict(name='kitchen', model='maple_cabinet_kitchen', at=[*origin, top], yaw=yaw), dict(name='stand', model=('robot_stand', dict(x1=.096, ground=round(top-.904, 4))), at=[0, 0, 0])],
                views=views(name), **more)


def first_places(loose_ones, **where):
    """What stood on the table from 18:09 to 18:10; where=...: another place (x, y, yaw) of one of them, None: not there.
    loose_ones: at most six can move (the engine's limit is 128 pairs), the others stand fast."""
    at = dict(orange_bowl=(.4964, .0932), blue_bowl=(.4055, .1762), green_bowl=(.5978, .1673), green_arch=(.4366, .2951, 178.9), peach_arch=(.5916, .0403, 160.6), green_bridge=(.5559, -.1528, 156.5),
              red_roll=(.6651, -.0686), yellow_roll=(.6616, -.1368), yellow_wedge=(.5704, -.0818, 60.4), purple_ring=(.5287, -.2083, 128.3), blue_ring=(.4369, -.1932, 34.5), purple_arch=(.5924, -.2679, 27.1),
              peach_roll=(.5965, -.3149), blue_square=(.7221, -.2665, 61.))
    at.update(where)
    colour = dict(red=RED, blue=BLUE, green=GREEN, purple=PURPLE, yellow=YELLOW, peach=PEACH)
    kind = dict(arch='arch', bridge='bridge', wedge='wedge', ring='ring_up', square='square')
    out = []
    for n, p in at.items():
        c, k = n.split('_')
        if p and k == 'bowl':
            o = (bowl(n, dict(orange=ORANGE_BOWL, blue=BLUE_BOWL, green=GREEN_BOWL)[c], p, beans=c == 'green'))
        elif p:
            o = (block(n, 'arch_flat' if n == 'purple_arch' else 'long_roll' if n == 'red_roll' else 'roll' if k == 'roll' else kind[k], colour[c], p, *p[2:]))
        if p:
            out.append(o if n in loose_ones else fast(o))
    out.append(dict(name='tape', model='produce_tape_dispenser', at=[.827, .320, .0002], yaw=109.))
    return out


FIRST = dict(top=.0997, origin=(.1436, -.0442), yaw=10.6)      # the table then


def stays(r, names, far=.03):
    """These have not moved."""
    import numpy as np
    return all(np.linalg.norm(r.track(n)[-1]-r.track(n)[0]) < far for n in names)
