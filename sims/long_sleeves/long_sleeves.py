"""Source: https://huggingface.co/datasets/simple-world-lab/HiFi-UMI-2K/resolve/main/chunk-0010/part-0000/videos/observation.images.head_main/chunk-000/file-000.mp4#t=8690,8722.2 | 8690–8722.2 s | Licence: CC BY 4.0

Simple World Lab, HiFi-UMI-2K, episode 488. The left sleeve goes across
the chest, then the right. Both hands bring the hem up over them.
Estimated from the head view assuming a child's shirt, 32 cm across
and 40 cm tall. Front and back move as one double layer of cotton knit
with turned hems. The neck has no separate opening. A row of stars
and a sailboat replace the lettering and illustration on the chest.
"""
import numpy as np
from PIL import Image, ImageDraw
from engine.materials import SHEETS, layers
from engine.soft import grid


def fabric():
    # One pixel per millimetre. The upper edge of the shirt is at y = 200.
    cloth = Image.new('RGB', (1024, 1024), '#f9f7ee')
    draw = ImageDraw.Draw(cloth)
    red = '#af2530'
    for side in (-1, 1):
        def at(x, y):
            return 512+side*x, 512+y
        seam = [at(160, 48), at(150, 79), at(71, 200)]
        draw.polygon(seam+[at(460, 220), at(460, -60), at(160, -60)], '#9daee8')
        draw.line(seam, '#7084bd', 3)
        draw.line([at(166, 48), at(156, 81), at(77, 200)], '#c8d2f5', 2)
        for x in (415, 420):
            draw.line([at(x, -40), at(x, 170)], '#7b8fc7', 2)
    draw.ellipse((432, 668, 592, 751), red)
    draw.ellipse((446, 686, 578, 749), '#faf6ef')
    for y in (324, 329):
        draw.line((352, y, 672, y), '#cfcbbf', 2)
    back = np.asarray(cloth)
    for x in range(432, 593, 40):
        angle = np.arange(10)*np.pi/5
        r = np.tile([20, 9], 5)
        draw.polygon(list(zip(x+r*np.sin(angle), 584+r*np.cos(angle))), '#8b2334')
    draw.ellipse((439, 504, 476, 541), '#f2b653')
    draw.polygon([(485, 474), (565, 474), (549, 456), (500, 456)], '#a54342')
    draw.polygon([(521, 482), (521, 546), (477, 482)], '#5065a4')
    draw.polygon([(528, 482), (528, 532), (560, 482)], '#89b7d5')
    for x in range(456, 577, 32):
        draw.arc((x-16, 428, x+16, 462), 0, 180, '#547a9d', 5)
    return np.asarray(cloth), back, 1.024


def shirt():
    flat, tri = grid((.88, .40), .0275)
    flat[:, 0] = np.interp(flat[:, 0], [-.44, -.165, .165, .44], [-.44, -.16, .16, .44])
    x, y = flat[tri].mean(1).T
    ids, faces = np.unique(tri[(abs(x) < .16) | (y > .06)], return_inverse=True)
    p, faces = flat[ids], faces.reshape(-1, 3)
    # Taper the sleeves and lower their outer ends. Scoop the neckline.
    x, y = p.T
    y -= np.maximum(abs(x)-.16, 0)*(.20+.28*(y-.13)/.14)
    y -= .028*np.sqrt(np.maximum(0, 1-(x/.068)**2))*np.clip((y-.14)/.06, 0, 1)
    x, y = p[faces].mean(1).T
    neck = (abs(x) < .08) & (y > .18-.019*np.maximum(0, 1-(x/.07)**2))
    hems = np.flatnonzero((abs(x) > .414) | (y < -.175) | neck)
    stuff = layers('tshirt', 2)
    return dict(name='shirt', net=(p, faces), stuff=stuff, faces=fabric(),
                patches={layers('tshirt', 4): hems.tolist()},
                at=(0, 0, 2*SHEETS[stuff]['half']+.00005))


scene = dict(task='hifi4_long_sleeves_0010_488', hands=2, exposure=.47, physics=dict(substeps=5),
             title='Fold both sleeves across the chest, then fold the bottom hem up to the shoulders over the sleeves. Leave the shirt in a flat rectangle on the table and let go.',
             objects=[dict(name='table', model=('table', dict(x0=-.45, x1=.45, y0=-.3, y1=.3)), at=[0, 0, 0]),
                      dict(name='room', model=('grey_room', dict(ground=-.74)), at=[0, 0, 0])],
             sheets=[shirt()],
             views=[dict(eye=(0, -.56, .86), target=(0, 0, .02), fov=55),
                    dict(eye=(0, -.06, 1.05), target=(0, 0, 0), fov=55)])


def success(r):
    c = r.sheet('shirt')
    x, y = c.flat.T
    p = c.p
    hem = p[y < -.199]
    shoulders = p[(abs(x) < .161) & (y > .17)]
    top = np.array([p[(abs(x-u)<.001) & (y>.17)][-1] for u in x[y < -.199]])
    # A cuff should reach the opposite half. Allow wrinkles and a few
    # centimetres of skew relative to a perfectly doubled rectangle.
    across = top[-1, :2]-top[0, :2]
    width = np.linalg.norm(across)
    axis = across/max(width, 1e-8)
    uv = (p[:, :2]-shoulders[:, :2].mean(0)) @ np.array([axis, [axis[1], -axis[0]]]).T
    cuffs = [s*uv[x*s > .439, 0].mean() for s in (-1, 1)]
    error = np.linalg.norm(hem-top, axis=1).mean()
    return dict(sleeves_in=max(cuffs)<0 and abs(uv[abs(x)>.161, 0]).max()<.213,
                hem_up=error<.065 and hem[:, 2].mean()>top[:, 2].mean(),
                rectangle=.24<width<.36 and .16<np.ptp(uv[:, 1])<.29 and .27<c.spread()<.46,
                flat=p[:, 2].max()<.065, on_table=c.touches('table'), still=c.still()<.008,
                released=c.let_go(), left_mm=cuffs[0]*1000, right_mm=cuffs[1]*1000, error_mm=error*1000)


def demo():
    from tools.run import path

    def hand(s):
        start = 0 if s < 0 else 3.6
        a = np.diag([-1, -1, 1])
        b = np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 1]])
        # The first pinch draws the whole shirt left by about 25 mm.
        cuff = .410 if s < 0 else .385
        keys = [(0, [s*cuff, .08, .09], a, .078)]
        if start:
            keys.append((start, keys[0][1], a, .078))
        for t, x, y, z, gap in [
                (.50, cuff, .08, .008, .078), (1.32, cuff, .08, .008, 0),
                (1.52, cuff, .08, .008, 0), (1.77, cuff-.013, .082, .078, 0),
                (2.07, .29, .09, .145, 0), (2.42, .060, .11, .135, 0),
                (2.74, -.066, .122, .04, 0), (2.90, -.066, .122, .029, 0),
                (3.66, -.066, .122, .029, .072), (3.96, -.066, .122, .125, .072),
                (4.56, .205, -.10, .13, .078)]:
            keys.append((t+start, [s*x, y, z], a, gap))
        for t, y, z, gap in [
                (9.01, -.17, .09, .078), (9.46, -.17, .008, .078),
                (10.28, -.17, .008, 0), (10.48, -.17, .008, 0),
                (10.78, -.15, .096, 0), (11.06, -.055, .147, 0),
                (11.38, .102, .123, 0), (11.67, .17, .038, 0),
                (12.47, .17, .034, .075), (12.87, .17, .135, .075)]:
            keys.append((t, [s*.123, y, z], b, gap))
        keys.extend([(t, [s*.25, -.1, .15], b, .06) for t in (13.52, 14.12)])
        return path(keys)

    return np.concatenate([hand(1), hand(-1)], axis=1)
