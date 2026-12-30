"""Source: https://holoassist.github.io/ (dataset) | 39–57 s | Licence: CDLA-Permissive-2.0

Open a flatbed scanner, take only the upper of two pages, turn it over, lay it inside the frame of the glass and shut the lid.

Recording: HoloAssist z046-june-24-22-printer_small, 39 to 57 s, CDLA-Permissive-2.0. The person opens the lid with the left hand while the right takes the page by its near edge, turns it over in the air, lays it on the glass, smooths it with the
palm, shuts the lid; here one arm does all of it in turn.
What makes it hard: an A4 page of copy paper hangs from the jaws like cloth and must be laid down from one end so that the printed side comes to lie below; the frame leaves it 3 mm lengthwise and 10 mm across. A page whose edge lies on the 2 mm
high frame buckles by 2 to 3 mm, and the shut lid hides it: laid 25 mm too far to the front, the lid still shuts and the page is not in.
Sizes: A4 is assumed and gives the rest from the frames: glass 300 x 220 mm free, frame 2 mm high (height estimated), lid 349 x 268 mm, .42 kg (guess), its hinge holds it where it is left (seen). Paper 80 g, .106 mm.
STAND-IN: two loose pages instead of about four; the upper one juts 24 mm over the edge of the desk, where the film shows it at the edge; a recess of 100 x 25 x 20 mm under the lid's front edge, so that the Franka's finger fits (the film's hand
lifts the lid by its corner); prints are drawn by us; no cable, no paper in the rear feed.
At reset, doing nothing fails; the path (57 s) passes, also with 13 rests of 10 s, and with 60 s each with the page in the air, half laid down, the lid half open, and just before letting go; laid 25 mm aside it fails in 3 of 3
directions, 1 to 3 mm aside it passes in 6 of 6; no contact lost. The path is ours; the player's outside camera is placed by hand.
"""
import numpy as np

from engine.materials import hinge

AT, GLASS = (-.13, 0, 0), .136                           # the scanner's place; height of its glass


def printed(table, n=420):
    """Upper side of a page: a table of pins and two drawings, or (the other sheet) six drawings. White paper else. Square of 297 mm."""
    a = np.full((n, n, 3), 246, np.uint8)
    mm = n/297.
    def bar(x, y, w, h, c=40):                           # mm from the middle
        i, j = int((148.5-y)*mm), int((148.5+x)*mm)
        a[i:i+max(1, round(h*mm)), j:j+max(1, round(w*mm))] = c
    if not table:
        for x in (-70, 5):
            for y in (120, 35, -50):
                for q in (0, 55):
                    bar(x, y-q, 65, 1, 70), bar(x+q*65/55, y, 1, 56, 70)
                bar(x+12, y-14, 34, 16, 90), bar(x+20, y-36, 9, 12, 110), bar(x+38, y-36, 16, 3, 110)
                bar(x, y-62, 48, 1.6, 110)
        return a
    bar(-45, 128, 90, 5)
    for k in range(18):
        y = 108-k*6.2
        bar(-62, y, 5, 4, 60), bar(57, y, 5, 4, 60), bar(-48, y-.8, 96, 1.6, 120 if k % 3 else (60, 90, 190))
    for x, y, w, h in ((-60, -30, 50, 1), (-60, -75, 50, 1), (-60, -30, 1, 46), (-10, -30, 1, 46), (10, -35, 50, 1), (10, -80, 50, 1), (10, -35, 1, 46), (60, -35, 1, 46), (-50, -45, 28, 10), (20, -52, 30, 9)):
        bar(x, y, w, h, 70)
    for k in range(5):
        bar(-62, -98-k*6, 118-9*(k % 3), 1.6, 110)
    return a


BLANK = np.full((8, 8, 3), 246, np.uint8)
SIZE = (.210, .297)

scene = dict(
    title='Put only the upper one of the two pages, the one with the table, in the scanner, whose lid is shut now. In the end this page lies flat on the glass with its printed side down and all four edges inside the grey frame, the lid is shut flat again, and the other page is still on the desk', task='page_on_scanner', exposure=.7, start_over='path first',
    objects=[
        dict(name='scanner', model='small_scanner', at=[*AT], joints=dict(lid=hinge(.42, .268, kind='stiff'))),
        dict(name='desk', model='scan_desk', at=[0, 0, 0]),
        dict(name='room', model=('loft', dict(x0=-1.8, x1=1.6, y0=-2.6, y1=1.0, floor='grey', back='white', left='windows')), at=[0, 0, -.80]),
    ],
    sheets=[dict(name=n, stuff='paper', size=SIZE, grid=.0148, at=(x, y, z), yaw=np.radians(w), faces=(printed(n == 'page'), BLANK, .297)) for n, x, y, z, w in (('other', .203, -.084, .00007, 0.), ('page', .195, -.1085, .0002, 3.))],
    views=[dict(eye=(.50, -.75, .75), target=(-.02, -.02, .10), fov=45), dict(eye=(-.70, -.45, .55), target=(-.05, 0, .12), fov=45)],
)


def success(r):
    c, o = r.sheet('page'), r.sheet('other')
    p = c.p-np.array(AT)
    a, b, d = p[c.tri].transpose(1, 0, 2)
    up = np.cross(b-a, d-a)[:, 2]
    wide, deep = abs(p[:, 0]).max(), abs(p[:, 1]).max()
    lid = r.angle('scanner/lid')
    return dict(print_down=(up < 0).all(), in_frame=wide < .1505 and deep < .1105, flat_on_glass=p[:, 2].max() < GLASS+.0015, lid_shut=lid < .8, other_on_desk=o.p[:, 2].max() < .02, let_go=c.let_go(), still=c.still() < .005,
                wide_mm=1e3*wide, deep_mm=1e3*deep, high_mm=1e3*(p[:, 2].max()-GLASS), lid_deg=lid)
