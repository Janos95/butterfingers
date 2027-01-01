"""HD-EPIC P01-20240203-152323 (CC BY-NC 4.0). Kitchen rough models in mm."""
from models import kit as K


@K.model
def roasting_dish(length, width, h, wall, corner, flare):
    """Base, sloping outer wall, rolled edge and inner wall."""
    loops = []
    for dr, z in ((-flare, 0), (-flare+2, 2), (0, h-3), (2, h-2), (2, h),
                  (-wall, h), (-wall, h-3), (2-flare-wall, 2+wall), (-flare-wall, wall)):
        x, y = length/2+dr, width/2+dr
        loops.append([(u*.001, v*.001, z*.001) for u, v in K.rounded_rect((-x, -y), (x, y), corner+dr)])
    return [K.loft('roaster', loops, K.material('nonstick', (.085, .063, .055), .42))]


@K.model
def pie(d, h):
    r = d/2
    prof = [(0, 0), (.74*r, 0), (.88*r, 2), (.97*r, .22*h), (r, .48*h),
            (.98*r, .7*h), (.89*r, .9*h), (.74*r, h), (.5*r, h-1), (0, h-1)]
    ob = K.revolve('pie', K.mm(prof), K.material('pastry', (.78, .39, .16)), 32)
    K.paint(ob, K.material('mince', (.25, .065, .029)), lambda p, n: p.z > .00093*h)
    return [ob]


@K.model
def dinner_plate_round(d, h):
    r = d/2
    prof = [(0, 0), (.61*r, 0), (.75*r, 2), (r, h-4), (r, h), (r-4, h), (.73*r, 7), (.58*r, 5), (0, 5)]
    return [K.revolve('plate', K.mm(prof), K.material('slate', (.037, .042, .058)), 48)]


@K.model
def roasting_black_spoon(length, width, depth, thick, reach, rise):
    """Bowl origin on underside at centre; handle runs towards -X."""
    black = K.material('nylon', (.022, .018, .019), .46)
    profile = [(0, 0), (.2, 0), (.4, .08), (.6, .25), (.78, .50), (.9, .76), (1, 1)]
    outer = [(r, z*depth) for r, z in profile]
    inner = [(r*(1-2*thick/width), z*(depth-thick)+thick) for r, z in profile]
    bowl = K.revolve('bowl', [(r*width/2000, z/1000) for r, z in outer+inner[::-1]], black, 36)
    for v in bowl.data.vertices:
        v.co.x *= length/width
    lo, hi = (-(reach+42)*.001, -.010, (rise-6)*.001), (-(reach-42)*.001, .010, (rise+6)*.001)
    grip = K.bisect(K.box('grip', lo, hi, black, .003, 2), lo, hi, .004)
    path = K.mm([(-reach+41, 0, rise), (-reach+56, 0, rise-2), (-length*.63, 0, depth+9), (-length*.48, 0, depth)])
    shaft = K.sweep('neck', path, K.rounded_rect((-.007, -.003), (.007, .003), .002, 3), black, up=(0, 1, 0))
    return [bowl, shaft, grip]


@K.model
def roasting_worktop():
    slab = K.bisect(K.box('slab', (-.45, -.70, -.035), (1.2, .70, 0), K.material('oak', (.43, .25, .14)), .002),
                    (-.45, -.70, -.035), (1.2, .70, 0), .15)
    return [slab, K.box('light', (-.1, -.45, 1.15), (.91, .30, 1.16), K.material('light', (1, 1, 1), emit=12)),
            K.box('wall', (-.5, .695, -.8), (1.3, .73, 1.7), K.material('wall', (.72, .72, .71)))]


@K.model
def pie_kitchen():
    from models.computer_and_scales import palette
    p = roasting_worktop()
    black, steel, green, gold, _, _ = palette()
    tile = K.material('cream_tile', (.75, .67, .54), .31)
    p += [K.box('backsplash', K.mm((x, 326, z)), K.mm((x+127, 337, z+65)), tile, .001, 2)
          for x in range(-350, 1100, 130) for z in range(0, 475, 68)]
    p += [K.box('board', (.264, .210, 0), (.735, .306, .010), gold, .003, 2),
          K.box('toaster', (.293, .221, .010), (.511, .303, .144), steel, .015, 2),
          K.box('slot', (.320, .241, .140), (.489, .269, .145), black, .002, 2),
          K.box('knife_block', (.630, .227, .010), (.717, .294, .131), gold, .003, 2),
          K.disc('jar', .043, 0, .094, green, 48, (.787, .178, 0), bevel=.003, segments=2),
          K.disc('lid', .045, .094, .103, steel, 48, (.787, .178, 0), bevel=.002, segments=2)]
    p += [K.box('grip', K.mm((x, 247, 126)), K.mm((x+12, 278, 208)), black, .004, 2) for x in (645, 671, 697)]
    return p
