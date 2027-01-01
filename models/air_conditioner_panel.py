"""The portable air conditioner of DROID TRI+52ca9b6a+2023-10-18 with its control panel: eight round keys that go in."""
from math import cos, radians, sin

import numpy as np

from models import kit as K
from models.locking_pot import GROUND

# the keys along the front from its corner beside the sofa: middle (m), name
KEYS = dict(power=.3525, clean=.3300, fan=.3075, mode=.2850, plus=.1695, minus=.1460, saver=.1220, timer=.0980)
DEEP, SLOPE, AT = .0030, 19., (.0565, .0082)            # how far a key goes in; the panel rises to the back; the row of keys: x, height of the panel there
SEGMENTS = dict(a=(0, .5, 1), b=(.5, .25, 0), c=(.5, -.25, 0), d=(0, -.5, 1), e=(-.5, -.25, 0), f=(-.5, .25, 0), g=(0, 0, 1))


@K.model
def ac_panel(w=.437, ground=GROUND, lit=True, moving=('power', 'clean', 'fan', 'mode', 'timer')):
    """Portable air conditioner on the floor: x to its back, y along its front from the corner beside the sofa's arm, z = 0 a little above the front's upper edge. The top slopes up to the back and bears the control
    panel: from +y an orange power key, three white keys, a display that shows 69 in blue, four white keys. The keys named in `moving` are slides of 3 mm on a spring."""
    white, bezel = K.material('locking_pot_ac_white', (.80, .81, .81), .35), K.material('locking_pot_ac_bezel', (.60, .61, .61), .45)
    grey, line = K.material('locking_pot_ac_grey', (.42, .44, .46), .5), K.material('locking_pot_ac_line', (.52, .53, .54), .5)
    dark, panel = K.material('locking_pot_ac_screen', (.012, .012, .030), .2), K.material('ac_panel', (.62, .63, .63), .4)
    chrome = K.material('locking_pot_ac_chrome', (.80, .80, .80), .2, .7)
    cap, orange = K.material('locking_pot_ac_cap', (.84, .85, .82), .3), K.material('locking_pot_ac_orange', (.93, .23, 0.), .6)
    blue = K.material('locking_pot_ac_blue', (.10, .16, 1.), .4, emit=3. if lit else 0.)
    led, ink = K.material('locking_pot_ac_led', (.09, .10, .13), .3), K.material('locking_pot_ac_ink', (.16, .17, .18), .6)
    g, t = ground, radians(SLOPE)
    front = K.extrude('ac_front',
                      [(.0190, g+.03), (.1250, g+.03), (.1250, .0100), (.1120, .0268), (.1000, .0230), (.0300, -.0011), (.0190, -.0090)],
                      0, w, white, .006, 3, 'xzy')
    mask = K.extrude('ac_mask', [(0, g+.05), (.0186, g+.05), (.0186, -.0140), (.0060, -.0140), (0, -.0200)], .008, w-.008, bezel, .004, 2, 'xzy')
    a, b, lo, hi = .060, w-.060, -.196, -.074
    K.cut(mask, K.box('hole', (-.02, a, lo), (.05, b, hi), grey))
    K.cut(front, K.box('hole', (.00, a, lo), (.085, b, hi), grey))
    parts = [front, mask, K.box('ac_foot', (.03, .03, g+.0002), (.33, w-.03, g+.0298), K.material('locking_pot_black', (.015, .015, .016), .5), .003, 1),
             K.extrude('ac_back', [(.1252, g+.03), (.360, g+.03), (.360, -.300), (.310, -.040), (.1252, -.004)], .020, w-.020, grey, .010, 3, 'xzy')]
    parts.append(K.box('ac_post', (.004, w/2-.008, lo+.0004), (.020, w/2+.008, hi-.0004), grey, .001, 1))
    for i, z in enumerate((lo+.030, lo+.074)):
        for j, (u, v) in enumerate(((a+.0006, w/2-.0084), (w/2+.0084, b-.0006))):
            parts.append(K.move(K.box(f'ac_slat_{i}{j}', (-.020, u, -.0015), (.020, v, .0015), grey, .0005, 1), (.026, 0, z), (0, 22, 0)))
    parts += [K.box(f'ac_fin_{i}', (.056, y-.0010, lo+.0004), (.080, y+.0010, hi-.0004), grey) for i, y in enumerate(np.linspace(a+.02, b-.02, 9))]
    parts.append(K.extrude('ac_tank', K.oval(w-.108, -.360, .056, .086, .092, 2.4, 40), -.0014, -.0002,
                           K.material('locking_pot_ac_tank', (.045, .075, .115), .25), axes='yzx'))
    parts += [K.box(f'ac_groove_{i}', (-.0010, .020, z), (-.0002, w-.020, z+.004), line) for i, z in enumerate((-.236, -.580))]
    # the panel: everything here in its own plane, u to the back, v along the front, h upward from it
    o = np.array([AT[0], 0, AT[1]])

    def lay(p):
        return K.move(p, tuple(o), (0, -SLOPE, 0))
    plate = K.box('ac_plate', (-.0200, .0760, .0004), (.0200, .3680, .0012), panel, .0003, 1)
    for n, v in KEYS.items():
        K.cut(plate, K.move(K.extrude('hole', K.circle(.0072, 24), -.01, .02, panel), (0, v, 0)))
    top = [plate]
    top += [K.box(f'ac_rim_{i}', p, q, chrome) for i, (p, q) in enumerate((((-.0216, .0744, .0004), (-.0202, .3696, .0015)),
            ((.0202, .0744, .0004), (.0216, .3696, .0015)), ((-.0200, .0744, .0004), (.0200, .0758, .0015)),
            ((-.0200, .3682, .0004), (.0200, .3696, .0015))))]
    top += [K.box('ac_screen_rim', (-.0155, .2095, .0014), (.0155, .2505, .0019), K.material('locking_pot_ac_white', (.80, .81, .81), .35), .0002, 1),
            K.box('ac_screen', (-.0140, .2110, .0021), (.0140, .2490, .0026), dark)]
    for k, (v0, on) in enumerate(((.2265, 'abcdfg'), (.2400, 'acdefg'))):
        for s in on:
            x, z, flat = SEGMENTS[s]
            du, dv = (.0010, .0030) if flat else (.0030, .0010)
            u, v = z*.0150, v0-x*.0078
            top.append(K.box(f'ac_digit_{k}{s}', (u-du, v-dv, .0028), (u+du, v+dv, .0031), blue))
    top += [K.move(K.revolve(f'ac_led_{i}', [(0, .0014), (.0014, .0014), (.0012, .0018), (0, .0018)],
                             blue if i == 0 and lit else led, 12), (u, v, 0)) for i, (u, v) in enumerate(((.0130, .2560),
                             (.0060, .2560), (-.0010, .2560), (-.0090, .2560), (-.0090, .2040), (.0060, .2040),
                             (.0130, .2040)))]
    top += [K.box(f'ac_word_{n}', (.0112, v-.0060, .0014), (.0134, v+.0060, .0016), ink) for n, v in KEYS.items()]
    top += [K.move(K.revolve(f'ac_ring_{n}', [(.0072, .0014), (.0088, .0014), (.0086, .0024), (.0074, .0024)], chrome, 32),
                   (0, v, 0)) for n, v in KEYS.items()]
    parts += [lay(p) for p in top]
    joints = {}
    for n, v in KEYS.items():
        # a key stands on the panel and goes in by DEEP: its foot stays above the white shell
        p = K.revolve(n, [(0, .0006+DEEP), (.0068, .0006+DEEP), (.0068, .0052), (.0062, .0062), (.0045, .0070), (0, .0074)],
                      orange if n == 'power' else cap, 32)
        K.move(p, rot=(0, -SLOPE, 0))
        parts.append(p)
        if n not in moving:
            K.move(p, (float(o[0]), v, float(o[2])))
            continue
        p.location = (float(o[0]), v, float(o[2]))
        joints[n] = dict(joint='slide', axis=[-sin(t), 0., cos(t)], limits=[-DEEP, 0.], q0=0., stiffness=300., rest=.004)
    return parts, joints
