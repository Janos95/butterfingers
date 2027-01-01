"""Source: https://y-haneji.github.io/EgoOops-project-page/ | EgoOops S1750003, 24–86 s | Licence: CC BY-SA 4.0
Yuto Haneji, videos-processed-720p/tsumiki/S1750003.MP4. Scripted adaptation.

Build on the five loose pieces already stacked. Estimate a 40 mm cube from the fingers and
instruction sheet. Beams about three and two and a half cubes long, posts two cubes tall,
half a cube thick. Assume painted wood throughout. Spread the supply pieces on the right
for the fingers, including the first post already in hand in the first frame. Omit the
tracking labels, paper and pen. One arm does the work without bracing the base.
"""
import numpy as np
from engine.materials import loose

X, Y = -.106, .240
colors = dict(blue=(.018, .07, .58), green=(.016, .36, .048),
              yellow=(.98, .75, .012), red=(.64, .018, .016))
pieces = []


def brick(name, color, length, height, x, y, z=0):
    size = (length, .040, height)
    model = 'play_brick', dict(size=size, tag=color, rgb=colors[color])
    pieces.append(dict(name=name, model=model, at=[x, y, z+.0001],
                       **loose('wood', round(650*np.prod(size), 5))))


for color, offset in zip(('blue', 'green', 'yellow'), (-.100, 0, .080)):
    brick(color+'_foot', color, .040, .040, X+offset, Y)
brick('blue_base', 'blue', .120, .020, X-.0605, Y, .0402)
brick('green_base', 'green', .100, .020, X+.0505, Y, .0402)

# Name, color, length, thickness, supply x/y, final center x from seam, final bottom.
moves = [
    ('blue_post', 'blue', .080, .020, .064, .205, -.109, .060),
    ('green_post', 'green', .080, .020, .064, .307, 0., .060),
    ('yellow_post', 'yellow', .080, .020, .064, .409, .089, .060),
    ('yellow_beam', 'yellow', .120, .020, .210, .444, -.0615, .140),
    ('red_beam', 'red', .100, .020, .210, .340, .0515, .140),
    ('yellow_roof', 'yellow', .080, .040, .197, .236, -.0415, .160),
    ('red_roof', 'red', .080, .040, .197, .132, .0415, .160),
    ('blue_cap', 'blue', .080, .040, .315, .333, 0., .200),
]
for args in moves:
    brick(*args[:6])

# Local triangle in XY, extruded in Z. Turn it onto a leg, with the slope outside.
q = .5**.5
for color, sign, y in [('blue', -1, .226), ('red', 1, .119)]:
    model = 'square_wedge', dict(leg=.048, t=.040, rgb=colors[color], tag=color)
    pieces.append(dict(name=color+'_slope', model=model, at=[.315, y+sign*.020, .0161],
                       quat=[q, 0, 0, q] if sign == 1 else [0, q, q, 0],
                       **loose('wood', .030)))

scene = dict(
    title=('Build the block house. Stand the thin blue, green and yellow posts upright at the left end, '
           'joint and right end of the base. Bridge the posts with the long yellow then red beams, '
           'meeting on green. Center a row of thick yellow then red blocks above them, then a blue block '
           'across that joint with blue and red triangles sloping down to left and right. Leave it standing.'),
    task="block_house", exposure=1.6,
    objects=pieces+[dict(name=n, model=n, at=[0, 0, 0]) for n in ('table', 'room')],
    views=[dict(eye=(.08, -.52, .55), target=(.045, .265, .08), fov=49),
           dict(eye=(-.38, -.38, .62), target=(.035, .260, .075), fov=49)],
)


def demo():
    from tools.run import path
    down = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
    side = np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0]])
    keys = [(0, (.064, .205, .18), down, .061)]

    def go(dt, p, rot=down, gap=.061):
        keys.append((keys[-1][0]+dt, p, rot, gap))

    def transfer(start, end, turn=False):
        a, b = np.array(start), np.array(end)
        up = np.array([0, 0, 1])
        R = side if turn else down
        grip = .034
        high = b+.073*up
        go(max(.55, np.linalg.norm(keys[-1][1]-(a+.130*up))/.40), a+.130*up)
        go(.48, a+.023*up)
        go(.23, a)
        go(.16, a)
        go(.29, a, down, grip)
        go(.18, a, down, grip)
        go(.65, a+up*(high[2]-a[2]), down, grip)
        go(max(1.25 if turn else .50, np.linalg.norm((b-a)[:2])/.39), high, R, grip)
        go(.37, b+.014*up, R, grip)
        go(.24, b, R, grip)
        go(.15, b, R, grip)
        go(.29, b, R)
        go(.13, b, R)
        go(.44, high, R)
        if turn:
            go(.90, high+[.120, 0, .044])

    for name, _, length, h, x, y, dx, z in moves:
        post = name.endswith('post')
        height = .011 if h == .020 else .021
        # The palm extends over both base beams on the first placement.
        # Grip nearer the top so that it clears them as the post comes down.
        offset = .026 if name == 'blue_post' else 0.
        transfer([x-offset, y, height], [X+dx+.001*post, Y, z+(.040 if post else height)+.001+offset], post)
    for sign, y in [(-1, .226), (1, .119)]:
        transfer([.315, y, .016], [X+sign*.060, Y, .217])
    go(.70, (X+.19, Y, .32))
    return path(keys)


def success(r):
    # Test centers relative to the base seam, including both overhangs of the roof.
    def center(n):
        p = r.points(n)
        return (p.max(0)+p.min(0))/2

    origin = (center('blue_base')+center('green_base'))/2+[.005, 0, 0]
    origin[2] = 0

    def placed(n, x, z, dx, dz=.006):
        return bool((abs(center(n)-origin-[x, 0, z]) < [dx, .015, dz]).all())

    names = [p['name'] for p in pieces]
    result = dict(base=all(placed(n, x, z, .021) for n, x, z in zip(
        names[:5], (-.100, 0, .080, -.0605, .0505), (.020, .020, .020, .050, .050))),
        steady=all(r.speed(n) < .020 for n in names), released=r.released(*names))
    for n, _, length, h, x, y, dx, z in moves:
        post = n.endswith('post')
        axis = r.frame(n)[0][:, 0]
        result[n] = (placed(n, dx, z+(length if post else h)/2, .014 if post else .018)
                     and abs(axis[2 if post else 0]) > .96)
    for n, sign in [('blue_slope', -1), ('red_slope', 1)]:
        R = r.frame(n)[0]
        result[n] = placed(n, sign*.068, .224, .017) and R[0, 0]*sign > .94 and R[2, 1] > .94
    return result
