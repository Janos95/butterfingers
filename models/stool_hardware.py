"""Upside-down stool with four cross-head screws, and a screwdriver. Leg frame and sizes after night_a1.py."""
from models import kit as K
from models.metric_thread import metric_stud, tooth
from models.thread_tools import cruciform

RING, POST, BORE = .105, .014, .009                      # the screws' distance from the middle; height of the posts over the table; depth of their thread
SCREW, CUP = .008, .003                                  # length of the thread under the head; floor of the sleeve, through which it goes


def _pin(name, r, a, b, mat, at=(0, 0, 0), rot=(0, 0, 0), n=32):
    return K.move(K.revolve(name, [(0, a), (r, a), (r, b), (0, b)], mat, n), at, rot)


def _frame():
    """Four bent legs on a cross of tubes, with a collar over each post. Upside down, z = 0 the table under the seat."""
    white = K.material('plotter_enamel', (.84, .82, .79), .35)
    parts = []
    for i in range(4):
        def place(ob):
            return K.move(ob, rot=(0, 0, 90*i))
        parts.append(place(K.move(K.revolve(f'collar{i}', [(.0086, POST+.0001), (.013, POST+.0001), (.013, .032), (.0086, .032)], white), (RING, 0, 0))))
        parts.append(place(_pin(f'bar{i}', .009, 0, .0945, white, (0, 0, .0226), (0, 90, 0))))
        path = [(.1165, 0, .0226), (.135, 0, .0226), (.148, 0, .030), (.156, 0, .045), (.180, 0, .245), (.205, 0, .445)]
        parts.append(place(K.sweep(f'leg{i}', path, K.circle(.009, 20), white, up=(0, 1, 0))))
    return parts


@K.model
def stool():
    """Seat and legs in one, as at least two screws always hold them together. z towards the side one sits on (down, when it lies upside down), z = 0 that side. Four posts with an M6 thread at (+-74.2, +-74.2) mm."""
    ivory = K.material('plotter_ivory', (.87, .84, .79), .45)
    seat = _pin('disc', .150, 0, .005, ivory, n=96)
    parts = [seat, K.revolve('rim', [(.146, .0045), (.150, .0045), (.150, .014), (.146, .014)], ivory, 96)]
    c = RING/2**.5
    r = .003-3*3**.5*.001/16+.00015
    spots = [(c, c), (-c, c), (-c, -c), (c, -c)]
    for i, (x, y) in enumerate(spots):
        parts.append(K.move(K.revolve(f'post{i}', [(r+.00025, POST-BORE-.0002), (.013, POST-BORE-.0002), (.013, POST), (r+.00025, POST)], ivory, 24),
                            (x, y, 0)))
    for i, (x, y) in enumerate([(a*s, b*t) for a, b in ((.029, .0785), (.0785, .029)) for s in (-1, 1) for t in (-1, 1)]):
        K.cut(seat, _pin('hole', .016, -.001, .006, ivory, (x, y, 0)))
        parts.append(K.move(K.revolve(f'ring{i}', [(.016, .0045), (.019, .0045), (.019, .013), (.016, .013)], ivory, 32), (x, y, 0)))
    parts += [K.move(p, rot=(0, 0, -45)) for p in _frame()]
    for p in parts:
        K.move(p, rot=(180, 0, 0))
    for i, (x, y) in enumerate(spots):                   # drawn in the frame of the turned seat, as the engine expects it
        parts.append(K.move(tooth(r, .001, BORE, True, ivory, 24, d=.006, play=.00015), (x, y, -POST)))
        parts[-1].name = f'thread{i}'
    return parts


@K.model
def stool_sleeve():
    """White plastic sleeve that sits in a collar; the screw's head lies on its floor, 16 mm under the edge. z = 0 its foot."""
    return [K.revolve('cup',
                      [(.0043, 0), (.0081, 0), (.0081, .0181), (.0103, .0181), (.0103, .022), (.0062, .022), (.0062, CUP-.0001), (.0043, CUP-.0001)],
                      K.material('plotter_nylon', (.93, .91, .86), .4), 18)]


@K.model
def flat_stool_screw():
    """M6 screw with a flat head and a cross (thread_tools.cross_screw, 8 mm long). z = 0 under the head, the thread towards +z."""
    mat = K.material('plotter_zinc', (.55, .56, .58), .3, .8)
    head = K.revolve('head', [(0, -.003), (.0055, -.003), (.0055, 0), (0, 0)], mat, 36)
    return [*metric_stud(length=SCREW), K.cut(head, cruciform('cross', mat, [(-3.4, 3.41, .915), (-.55, .845, .425)]))]


@K.model
def stool_cross_driver():
    """Screwdriver, 198 mm. z = 0 the tip, the handle towards -z."""
    steel, grip = K.material('plotter_chrome', (.59, .61, .63), .3, .8), K.material('plotter_grip', (.11, .035, .03), .5)
    side = [(0, -.198), (.009, -.198), (.0125, -.195),
            (.0140, -.190)]+[(.0140, -z*.001) for z in range(180, 119, -10)]+[(.0125, -.112), (.0095, -.106),
            (.0095, -.100), (0, -.100)]
    return [cruciform('tip', steel, [(-2.55, 3.12, .81), (0, .825, .37)]),
            K.revolve('shaft', [(0, -.1005), (.0032, -.1005), (.0032, -.00255), (0, -.00255)], steel, 24),
            K.revolve('handle', side, grip, 24)]


@K.model
def grey_desk(size=(1.5, .80), height=.74):
    """Light grey desk. The origin is the middle of its near edge, z = 0 its top."""
    top, leg = K.material('grey_desk', (.70, .70, .69), .45), K.material('plotter_desk_leg', (.30, .30, .31), .4, .5)
    x, y = size[0]/2, size[1]
    return [K.box('top', (-x, 0, -.026), (x, y, 0), top, .003, 2)]+[K.box(f'leg{i}', (a-.025, b-.025, -height),
                  (a+.025, b+.025, -.0262),
                  leg) for i, (a, b) in enumerate(((-x+.06, .06), (x-.06, .06), (-x+.06, y-.06), (x-.06, y-.06)))]
