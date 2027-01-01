"""Source: https://huggingface.co/datasets/EgoSteer/EgoSteer-RealWorld/resolve/main/videos/observation.images.chest/chunk-000/file-279.mp4#t=173.8,177.4 | 173.8–177.4 s | Licence: Apache 2.0

EgoSteer episode 6310, 1.2–4.8 s. Lift the bottom right corner of June
and turn the page over the top to reveal July. Compared to the ball
(assume 65 mm) the calendar looks about 210 x 140 mm. Stand depth, mass,
friction, card stock and curl estimated. The comb is a line of pivots
at the tips of its teeth. Remaining pages lumped into the stand.
"""
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from engine.materials import loose
from engine.soft import grid
from tools.run import path


def month(m):
    image = Image.new('RGB', (840, 840), '#fcfbf5')
    d = ImageDraw.Draw(image)
    ink = '#374863'
    def write(x, y, s, size, colour=ink):
        d.text((x, y), str(s), fill=colour, font=ImageFont.load_default(size), anchor='mm')
    d.rectangle((0, 140, 185, 278), fill='#9a5681' if m == 6 else '#83ac43')
    write(53, 218, m, 86, 'white')
    write(130, 202, 2026, 25, 'white')
    write(130, 238, 'JUN' if m == 6 else 'JUL', 28, 'white')
    for y in range(186, 270, 26):
        d.line((203, y, 816, y), '#cad2d5', 2)
    d.rectangle((0, 278, 840, 306), fill='#1379a3')
    for i, s in enumerate('SUN MON TUE WED THU FRI SAT'.split()):
        write(i*120+60, 292, s, 17, 'white')
    for j in range(30+(m == 7)):
        row, col = divmod(j+(1 if m == 6 else 3), 7)
        x, y = 120*col, 306+row*78
        d.rectangle((x, y, x+120, y+78), outline='#cdd6d9', width=2)
        write(x+60, y+33, j+1, 31, '#be5356' if col == 0 else ink)
    return image


origin = np.array([0., .32, .1631])
flat, triangles = grid((.210, .140), .020)
x, y = flat.T
curl = .013*(np.maximum(-y-.010, 0)/.06)**2
leaf = np.c_[flat, curl]
c, s = np.cos(np.radians(18)), np.sin(np.radians(18))
start = origin+np.c_[x, s*(y-.070)-c*curl, c*(y-.070)+s*curl]

scene = dict(
    title='Turn the June page up and over the top binding to hang behind the desk calendar, leaving July visible. Leave the calendar standing and let go.',
    exposure=1.6, task='egosteer_6310_turn_desk_calendar',
    objects=[dict(name='calendar', model='desk_calendar', at=origin.tolist(), **loose('paper', .185)),
             dict(name='table', model='table', at=[0, 0, 0]),
             dict(name='room', model='room', at=[0, 0, 0])],
    sheets=[dict(name='June', stuff='card', net=(leaf, triangles), start=start,
                 stitches={'calendar': np.flatnonzero(y == y.max())},
                 faces=(np.asarray(month(6))[::-1].copy(), np.full((8, 8, 3), 246, np.uint8), .210))],
    views=[dict(eye=(.23, -.27, .36), target=(0, .32, .13), fov=38),
           dict(eye=(.51, .57, .39), target=(0, .32, .13), fov=41)])


def success(r):
    page = r.sheet('June')
    bottom = r.local(page.edge('front'), 'calendar')
    R, p = r.frame('calendar')
    return dict(behind=bottom[:, 1].min() > .03, hanging=bottom[:, 2].max() < -.11,
                standing=R[2, 2] > .97 and abs(p[2]-.163) < .01,
                released=page.let_go() and r.released('calendar'), settled=page.still() < .005)


def demo():
    # Approach from the right, slip a fingertip under the corner,
    # then support the underside as the card turns over the binding.
    a = np.radians(27)
    C, S = np.cos(a), np.sin(a)
    side = np.array([[0, -S, C], [1, 0, 0], [0, C, S]])
    keys = []
    def point(t, x, dy, z):
        keys.append((t, [x/1000, .32+dy/1000, z/1000], side, .002))
    point(0, 212, -156, 140)
    point(.39, 142, -70, 16)
    point(.57, 99, -67, 15)
    point(.70, 99, -67, 15)
    point(.84, 98, -66, 44)
    point(.98, 95, -75, 76)
    for i, deg in enumerate(range(45, 212, 15)):
        angle = np.radians(deg)
        point(1.06+.096*i, 92, -105*np.sin(angle), 163-105*np.cos(angle))
    point(2.34, 176, 85, 270)
    point(3.38, 211, 58, 296)
    return path(keys)
