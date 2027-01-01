"""chickpeas_to_bowl: gas hob with a baking tray on its grates, a white bowl on kitchen scales, a table spoon. HD-EPIC P07-20240529-134410, 838 to 850 s; sizes by eye against the hob (580 mm) and the peas (8 mm)."""
import numpy as np

from models import kit as K
from models.kitchen_island import bar, bowl

TRAY = dict(x=.130, y=.190, wall=.018, flare=.009, r=.028, fillet=.005, thick=.0012)      # half sizes of the flat floor
SPOON = dict(L=.195, a=.031, b=.021, depth=.0090, wide=.0060, thick=.0012)


@K.model
def pea_baking_tray():
    """Origin: 1.2 mm under the middle of the floor. The floor is 9 mm thick, or a hard push with the spoon sends a pea through it."""
    t = TRAY
    m = K.material('peas_enamel', (.030, .026, .028), .38)
    out = [(0, -.008), (t['fillet']*.6, -.0076), (t['fillet'], .003), (t['fillet']+t['flare'], t['wall']+t['thick']-.0015),
           (t['fillet']+t['flare']+.0055, t['wall']+t['thick']-.0010),
           (t['fillet']+t['flare']+.0060, t['wall']+t['thick']+.0002),
           (t['fillet']+t['flare']+.0050, t['wall']+t['thick']+.0010), (t['fillet']+t['flare']-.0012, t['wall']+t['thick'])]
    f, k = t['fillet'], t['thick']
    inn = [(f+(t['flare']-.0015)*u-k*.4, k+f+(t['wall']-f)*u*.98) for u in (.9, .5, .1)]+[(f*np.sin(a)-k*.4*np.sin(a),
            k+f*(1-np.cos(a))) for a in np.radians((65, 45, 25, 8))]
    loops = [[(x, y, z) for x, y in K.rounded_rect((-t['x']-e, -t['y']-e), (t['x']+e, t['y']+e), t['r']+e, 8)] for e, z in out+inn]
    return [K.loft('tray', loops, m)]


@K.model
def pasta_bowl():
    m = K.material('peas_glaze', (.86, .87, .88), .18)
    return [K.revolve('bowl', [(0, 0), (.048, 0), (.050, .003), (.074, .014), (.090, .032), (.0965, .0455), (.0950, .0470),
                               (.0930, .0462), (.0865, .0335), (.0710, .0175), (.0500, .0072), (.030, .0050),
                               (0, .0045)], m, 64)]


@K.model
def pea_table_spoon():
    """Lies on z = 0, the end of the handle at the origin, the bowl at +x. The handle is 12 mm wide and 2.4 mm thick where it is held."""
    s = SPOON
    m = K.material('peas_steel', (.74, .74, .76), .22, .9)
    H, rim, w, k = s['L']-2*s['a'], s['depth']+.0012, s['wide'], s['thick']
    line = [(0, 0, .0085), (.0015, 0, .0087), (.006, 0, .0092), (.020, 0, .0106), (.050, 0, .0122), (.085, 0, .0126),
            (.108, 0, .0122), (H-.005, 0, rim+.0026), (H+.006, 0, rim-.0002), (H+.012, 0, rim-.0040)]
    half = [(w*.45, k*.7), (w*.75, k), (w, k), (w, k), (w, k), (w*.92, k), (.0040, .0022), (.0040, .0022), (.0060, .0016), (.0050, .0013)]
    ob = K.join(bowl('peas_spoon_bowl', s['L']-s['a'], s['a'], s['b'], s['depth'], .0013, m, rim), bar('peas_spoon_bar', line, half, m))
    return [ob]


@K.model
def pea_kitchen():
    """Origin: worktop, under the robot's base. The hob's grates carry the tray at z = .037, the scales the bowl at z = .022."""
    from models.room import lamps
    M = K.material
    wood, steel, iron = M('peas_oak', (.46, .30, .18), .5), M('peas_hob', (.42, .43, .45), .3, .8), M('peas_iron', (.03, .03, .032), .6)
    tile, joint, black = M('peas_tile', (.80, .83, .86), .2), M('peas_joint', (.25, .27, .30), .8), M('peas_black', (.02, .02, .022), .35)
    glass = M('peas_blue', (.10, .35, .75), .3)
    x0, x1, y0, y1 = .245, .775, -.165, .415
    P = [K.box('top_front', (.10, -1.1, -.04), (x0-.0005, 1.1, 0), wood, .002, 1),
         K.box('top_back', (x1+.0005, -1.1, -.04), (.90, 1.1, 0), wood, .002, 1),
         K.box('top_right', (x0, -1.1, -.04), (x1, y0-.0005, 0), wood, .002, 1),
         K.box('top_left', (x0, y1+.0005, -.04), (x1, 1.1, 0), wood, .002, 1),
         K.box('hob', (x0, y0, -.02), (x1, y1, .006), steel, .003, 2),
         K.box('doors', (.14, -1.1, -.90), (.90, 1.1, -.0405), M('peas_doors', (.70, .70, .68), .6))]
    for i, (x, y, r) in enumerate(((.40, .0, .036), (.40, .26, .028), (.64, .0, .028), (.64, .26, .045))):
        P += [K.move(K.revolve(f'cup{i}', [(0, .0061), (r+.012, .0061), (r+.010, .014), (0, .014)], steel, 32), (x, y, 0)),
              K.move(K.revolve(f'cap{i}', [(0, .0141), (r, .0141), (r, .021), (r-.003, .024), (0, .024)], iron, 32), (x, y, 0))]
    for side, (a, b) in enumerate(((y0+.02, .117), (.133, y1-.02))):                                           # two grates: frame, bars across, feet
        for i, x in enumerate((x0+.035, .515, x1-.030)):
            P.append(K.box(f'bar{side}{i}', (x-.005, a, .025), (x+.005, b, .0365), iron, .001, 1))
        for i, y in enumerate(np.linspace(a+.005, b-.005, 4)):
            P.append(K.box(f'rod{side}{i}', (x0+.036, y-.005, .0252), (x1-.031, y+.005, .0367), iron, .001, 1))
        for i, x in enumerate((x0+.035, x1-.030)):
            for j, y in enumerate((a+.006, b-.006)):
                P.append(K.box(f'foot{side}{i}{j}', (x-.005, y-.006, .0062), (x+.005, y+.006, .0251), iron))
    P += [K.box('scale', (.375, -.425, .0002), (.555, -.255, .0216), black, .006, 3),
          K.box('scale_face', (.380, -.395, .010), (.3795, -.330, .019), glass)][:1]
    P += [K.box('board', (.60, -.62, .0002), (.86, -.24, .024), M('peas_board', (.62, .42, .24), .55), .004, 2),
          K.box('block', (.785, .430, .0002), (.885, .490, .20), M('peas_block', (.66, .46, .27), .5), .005, 2)]
    for i, y in enumerate((.443, .460, .477)):
        P.append(K.box(f'knife{i}', (.820, y-.006, .2003), (.843, y+.006, .285+.012*i), black, .003, 2))
    P += [K.move(K.revolve('ramekin', [(0, 0), (.026, 0), (.036, .040), (.034, .040), (.025, .004), (0, .004)],
                           M('peas_white', (.85, .85, .84), .3), 32), (.85, -.10, .0002)), K.move(K.revolve('sauce',
                           [(0, 0), (.026, 0), (.028, .003), (.028, .12), (.012, .16), (.012, .19), (0, .19)],
                           M('peas_plum', (.18, .03, .12), .3), 32), (.85, .56, .0002))]
    P += [K.box('wall', (.905, -1.4, -.90), (1.0, 1.4, 1.5), joint)]
    for j in range(8):
        for i in range(-7, 7):
            y = i*.20+(.10 if j % 2 else 0)
            P.append(K.box(f'tile{j}_{i}', (.900, y+.0015, .002+j*.10), (.9052, y+.1985, .0995+j*.10), tile, .001, 1))
    return P+lamps([(.35, -.45), (.45, .45), (-.3, 0)], 1.5)
