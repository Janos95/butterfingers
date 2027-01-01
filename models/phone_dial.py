"""Rough models for the old telephone of RH20T (CC BY-NC 4.0, non-commercial), configuration 1, episode 3663."""
from math import cos, pi, radians, sin

from PIL import Image, ImageDraw, ImageFont

from models import kit as K

DIAL, TILT = (.075, 0, .122), 45.                        # the dial's middle on its face, in the phone's frame; its axis leans from upright towards +x
RING, HOLE, PITCH, FIRST = .0355, .00625, 25.8, 29.      # circle of the finger holes, a hole's radius, from hole to hole, where hole 1 is: degrees counter-clockwise from the right, seen from the front
STOP, KEYS = -35., '1234567890*#'


def _dial(path, numbers):
    """Picture over 92 x 92 mm, seen from the front: the dial with its medal and the paper around hole 4, or the disc below it with the numbers."""
    n = 1024
    px = lambda r, a: (n/2+r*n/.092*cos(radians(a)), n/2-r*n/.092*sin(radians(a)))
    im = Image.new('RGB', (n, n), (196, 170, 118) if numbers else (168, 140, 92))
    d = ImageDraw.Draw(im)
    if numbers:
        for k, c in enumerate(KEYS):
            t = Image.new('L', (110, 110))
            ImageDraw.Draw(t).text((55, 55), c, 255, font=ImageFont.load_default(size=92), anchor='mm', stroke_width=3)
            x, y = px(RING, FIRST+PITCH*k)
            im.paste((62, 28, 14), (int(x)-55, int(y)-55), t)
    else:
        disc = lambda r, c: d.ellipse([n/2-r*n/.092, n/2-r*n/.092, n/2+r*n/.092, n/2+r*n/.092], c)
        disc(.0250, (226, 200, 140)), disc(.0238, (120, 122, 118))
        for k in range(24):
            d.line([px(.008, 15*k), px(.021, 15*k+20)], (176, 178, 172), 7)
        disc(.0085, (190, 190, 184))
        a = FIRST+PITCH*3
        d.polygon([px(.0268, a-14), px(.0268, a+14), px(.0438, a+11), px(.0438, a-11)], (232, 230, 224))
        for k in range(26):
            a = STOP-14+k*1.6
            d.line([px(.028, a), px(.040, a+4)], (128, 104, 66), 4)
    im.save(path)
    return path


@K.model
def dark_phone():
    """Old-fashioned telephone, dark red with gilt, its handset on the fork (fixed here). It faces +x, the origin is on the table below its middle. The dial turns clockwise, 0 at rest."""
    red, gilt = K.material('dial_red', (.17, .045, .04), .22), K.material('dial_gilt', (.50, .38, .16), .38, .7)
    brass = K.material('dial_brass', (.80, .62, .30), .25, .8)
    face = K.material('dial_face', rough=.38, metal=.25, image=_dial(K.TEX/'dial_dial.png', False))
    disc = K.material('dial_numbers', rough=.5, image=_dial(K.TEX/'dial_numbers.png', True))
    black = K.material('dial_black', (.03, .025, .025), .35)
    sq = lambda a, r, z: [(x, y, z) for x, y in K.rounded_rect((-a, -a), (a, a), r, 8)]
    parts = [K.loft('body', [sq(.086, .02, .010), sq(.085, .022, .026), sq(.079, .024, .045), sq(.066, .026, .070),
                             sq(.054, .026, .095), sq(.046, .028, .120), sq(.042, .030, .132)], red)]
    parts.append(K.loft('skirt', [sq(.091, .016, .008), sq(.093, .016, .011), sq(.092, .016, .019), sq(.088, .018, .023)], gilt))
    for i, (sx, sy) in enumerate(((1, 1), (1, -1), (-1, 1), (-1, -1))):
        foot = [(0, 0), (.014, 0), (.019, .003), (.021, .009), (.019, .018), (.0205, .024), (.017, .034), (.011, .046), (.005, .054), (0, .056)]
        parts.append(K.move(K.revolve(f'foot_{i}', foot, gilt, 20), (sx*.086, sy*.086, 0)))
    star = lambda r, z, w=.055: [(r*(1+w*cos(20*t))*cos(t), r*(1+w*cos(20*t))*sin(t), z) for t in [2*pi*k/120 for k in range(120)]]
    parts.append(K.loft('neck', [star(.044, .130, .02), star(.042, .137), star(.036, .152), star(.030, .172),
                                 star(.025, .192), star(.024, .204), star(.026, .208, .02)], gilt))
    parts.append(K.revolve('fork', [(0, .207), (.018, .207), (.018, .214), (.010, .219), (.010, .230), (.016, .234), (.016, .238), (0, .238)], brass, 32))
    n = 25
    parts.append(K.sweep('grip', [(0, -.092+.184*k/(n-1), .247+.004*cos(pi*(k/(n-1)-.5))) for k in range(n)], K.circle(.0115, 16), red, (0, 0, 1)))
    for s in (-1, 1):
        cup = [(0, .196), (.022, .196), (.027, .200), (.027, .207), (.018, .216), (.014, .230), (.0150, .252), (.011, .259), (0, .261)]
        parts.append(K.move(K.revolve(f'cup_{s}', cup, brass, 32), (0, s*.096, 0)))
    turn = lambda ob, a=0.: K.move(K.move(ob, rot=(0, 0, a)), DIAL, (0, TILT, 0))
    parts.append(turn(K.revolve('housing', [(0, -.066), (.046, -.066), (.049, -.030), (.0505, -.012), (.0495, -.0065), (0, -.0065)], black, 64)))
    back = K.revolve('numbers',
                     [(0, -.0066), (.0432, -.0066)]+[(.0432, -.0045)]+[(r, -.0045) for r in (.0390, .0355, .0320, .025, .012)]+[(0, -.0045)],
                     disc, 72)
    parts.append(turn(K.fit_uv(back, (-.046, .046), (.046, -.046), (1, 0))))
    # the stop: a brass finger that reaches over the dial from its edge, 1.2 mm above it
    stop = [(.0452, -.0068), (.0500, -.0068), (.0502, .0020), (.0485, .0040), (.0440, .0044), (.0360, .0042),
            (.0290, .0036), (.0275, .0024), (.0280, .0012), (.0360, .0012), (.0440, .0012), (.0452, .0004)]
    parts.append(turn(K.extrude('stop', stop[::-1], -.0024, .0024, brass, .0006, 2, axes='xzy'), STOP+90))
    dial = K.revolve('dial', [(0, -.0030), (.020, -.0030), (.0430, -.0030), (.0438, -.0024), (.0440, -.0015),
                              (.0437, -.0005), (.0428, 0), (.0250, 0), (.0238, -.0003), (.012, -.0001), (0, 0)], face, 96)
    for k in range(12):
        a = radians(FIRST+PITCH*k+90)
        w = HOLE
        K.cut(dial, K.move(K.revolve('hole', [(0, -.004), (w, -.004), (w, -.0022), (w, -.0008), (w+.0009, .0001), (w+.0009, .001), (0, .001)], face, 32),
                           (RING*cos(a), RING*sin(a), 0)))
    K.fit_uv(dial, (-.046, .046), (.046, -.046), (1, 0))
    K.move(dial, rot=(0, TILT, 0)).location = DIAL
    s = sin(radians(TILT))
    return parts+[dial], dict(dial=dict(joint='hinge', axis=[-s, 0., -cos(radians(TILT))], limits=[0., 5.2], q0=0.))


@K.model
def beech_stick(length=.110, r=.0045):
    """Beech dowel along x, the origin in its middle."""
    wood, h = K.material('dial_beech', (.80, .62, .38), .55), length/2
    n = 28
    side = [(r, -h+.0006+(length-.0012)*k/n) for k in range(n+1)]
    return [K.move(K.revolve('stick', [(0, -h), (r-.0006, -h)]+side+[(r-.0006, h), (0, h)], wood, 24), rot=(0, 90, 0))]


@K.model
def phone_table():
    """Table with a printed cotton cloth: white, red, blue and yellow fields between black bands. The origin is on the cloth, the robot stands at x = 0."""
    n, path = 1400, K.TEX/'dial_cloth.png'
    im = Image.new('RGB', (n, n), (22, 22, 26))
    d = ImageDraw.Draw(im)
    fields = [(0, 0, 300, 260, 'w'), (330, 0, 700, 260, 'r'), (730, 0, 1100, 260, 'b'), (1130, 0, 1400, 260, 'y'),
              (0, 290, 300, 620, 'b'), (330, 290, 700, 420, 'w'), (330, 450, 700, 900, 'w'), (730, 290, 1100, 900, 'b'),
              (1130, 290, 1400, 620, 'w'), (1130, 650, 1400, 1100, 'y'), (0, 650, 300, 900, 'r'), (0, 930, 300, 1400, 'y'),
              (330, 930, 700, 1090, 'w'), (330, 1120, 700, 1400, 'r'), (730, 930, 1100, 1400, 'w'),
              (1130, 1130, 1400, 1400, 'r')]
    for a, b, c, e, k in fields:
        d.rectangle([a, b, c, e], dict(w=(226, 220, 206), r=(188, 22, 28), b=(26, 38, 112), y=(236, 196, 28))[k])
    im.save(path)
    top = K.box('cloth', (-.30, -.75, -.0015), (.98, .65, 0), K.material('dial_cloth', rough=.95, image=path), .0005, 1)
    K.fit_uv(top, (-.75, -.30), (.65, .98), (1, 0))
    return [top, K.box('table', (-.34, -.80, -.04), (1.02, .70, -.0016), K.material('dial_alu', (.66, .67, .68), .35, .5), .002, 2)]
