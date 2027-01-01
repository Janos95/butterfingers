"""Circuit board, black test fixture with two locating pins, grey box with compartments, for board_on_pins (dopaul/pcb_placement_v1, Apache-2.0). Millimetres here."""
from math import cos, pi

from models import kit as K

HOLES = (-38., 4.)                                       # along the board, from its middle
HOLE, PIN = 1.7, 1.5                                     # radii
THICK = 1.6


def B(name, lo, hi, mat):
    return K.box(name, [a*.001 for a in lo], [a*.001 for a in hi], mat)


def tube(name, x, y, z0, z1, r, mat, n=24, tip=0.):
    p = [(0, z0), (r, z0), (r, z1-tip), *([(r-tip*.4, z1-tip*.3), (r-tip, z1)] if tip else [(r, z1)]), (0, z1)]
    return K.move(K.revolve(name, [(a*.001, b*.001) for a, b in p], mat, n), (x*.001, y*.001, 0))


@K.model
def circuit_board():
    """128 x 32 x 1.6 mm, z = 0 its underside, parts on top; it is held at the end y = -64."""
    white, black = K.material('grinder_white_pcb', (.86, .87, .84), .4), K.material('grinder_part', (.05, .05, .055), .5)
    blue, grey = K.material('grinder_terminal', (.10, .35, .62), .4), K.material('grinder_coil', (.25, .25, .26), .5)
    label, yellow = K.material('grinder_tag', (.93, .93, .90), .6), K.material('grinder_can', (.82, .78, .45), .35, .3)
    green = K.material('grinder_green_pcb', (.05, .28, .16), .4)
    half = [(16, y) for y in range(-64, 65, 4)]
    out = [(a*.001, b*.001) for a, b in half+[(8, 64), (0, 64), (-8, 64)]+[(-a, b) for a, b in half[::-1]]+[(-8, -64), (0, -64), (8, -64)]]
    ob = K.extrude('board', out, 0, THICK*.001, white)
    for y in HOLES:
        K.cut(ob, tube('hole', 0, y, -1, 3, HOLE/cos(pi/32), white, 32))
    for lo, hi, m in (((-13, 52, 1.5), (3, 62, 11), blue), ((5, 54, 1.5), (13, 61, 7), label),
                      ((-7, 28, 1.5), (6, 41, 7), grey), ((8, 30, 1.5), (14, 40, 4), black),
                      ((-13, 32, 1.5), (-9, 40, 3.5), black),
                      ((8, 2, 1.5), (14.5, 10, 3), black), ((-9, -10, 1.5), (8, -4, 9), black),
                      ((-11, -22, 1.5), (7, -11, 8), label), ((9.5, -20, 1.5), (13.5, -9, 5), black),
                      ((-3, -32, 1.5), (5, -24, 3.5), black),
                      ((-4, -53, 1.5), (6, -44, 8), black), ((-11, -62, 1.5), (9, -55, 10), blue),
                      ((9, 12, 1.5), (13, 25, 3), black), ((-13, 12, 1.5), (-5, 16, 6), black),
                      ((-12, 45, 1.5), (12, 49, 2.6), label), ((-13, -42, 1.5), (-8, -30, 3), green)):
        K.join(ob, B('part', lo, hi, m))
    K.join(ob, K.move(K.revolve('can', [(0, 0), (.0055, 0), (.0055, .013), (0, .013)], yellow, 20), (-.0145, .0005, .0069), (0, 90, 0)))
    K.join(ob, K.move(K.revolve('cap', [(0, 0), (.004, 0), (.004, .009), (0, .009)], black, 16), (-.009, -.027, .0015)))
    ob.name = 'board'
    return [ob]


@K.model
def black_fixture():
    """Black test fixture, z = 0 the table, 62 mm high; the board lies along y with its middle over the origin. Two steel pins stand 3.4 mm out of its top."""
    black, base = K.material('grinder_fix', (.035, .035, .04), .35), K.material('grinder_base', (.06, .06, .10), .5)
    steel, clear = K.material('grinder_steel2', (.80, .80, .82), .25, .8), K.material('grinder_acryl', (.90, .92, .95), .2)
    top = [B('left', (-70, -88, 48), (-36, 95, 62), black), B('right', (36, -88, 48), (64, 95, 62), black), B('mid', (-15, -88, 48), (15, 95, 62), black),
           B('gap_l', (-35.99, -36, 48), (-15.01, 95, 62), black), B('gap_r', (15.01, -36, 48), (35.99, 95, 62), black),
           B('low_l', (-35.99, -88, 48), (-15.01, -36.01, 49), black),
           B('low_r', (15.01, -88, 48), (35.99, -36.01, 49), black)]
    parts = [B('base', (-85, -100, 0), (165, 110, 47.99), base), *top, B('ridge', (-84, -95, 48), (-72, 100, 57), black),
             B('foot', (74, -34, 48), (160, 70, 58), black), B('column', (100, 0, 58.01), (140, 40, 190), black),
             B('arm', (40, 8, 150), (99.9, 32, 164), black), B('shoe', (30, 5, 120), (55, 35, 149.9), black),
             B('bar', (20, -30, 190.01), (150, -22, 197), clear), B('bar_2', (20, 62, 190.01), (150, 70, 197), clear),
             B('bar_3', (50, -21.9, 190.01), (70, 61.9, 196), clear)]
    for i, y in enumerate(HOLES):
        parts.append(tube(f'pin_{i}', 0, y, 62.001, 65.4, PIN, steel, 32, .5))
    for i, (x, y) in enumerate(((-60, 85), (-40, 86), (40, 85), (56, 85), (-60, -78), (56, -78), (90, -20), (90, 60))):
        parts.append(tube(f'bolt_{i}', x, y, 62.001 if x < 70 else 58.001, 63.2 if x < 70 else 59.5, 3.2, steel, 12))
    return parts


@K.model
def grey_box(nx=6, ny=11, cell=(41., 24.), high=118., inner=72.):
    """Open box with thin compartments; z = 0 the table, the origin the middle of its floor's outside."""
    grey, purple = K.material('grinder_tote', (.44, .46, .48), .55), K.material('grinder_divider', (.36, .30, .38), .6)
    X, Y = nx*cell[0]/2+6, ny*cell[1]/2+6
    parts = [B('floor', (-X-3, -Y-3, 0), (X+3, Y+3, 4), grey)]
    for s in (1, -1):
        parts += [B(f'long_{s}', (min(s*X, s*(X+3)), -Y-3, 4.01), (max(s*X, s*(X+3)), Y+3, high), grey),
                  B(f'short_{s}', (-X+.01, min(s*Y, s*(Y+3)), 4.01), (X-.01, max(s*Y, s*(Y+3)), high), grey),
                  B(f'rim_{s}', (min(s*(X+3.01), s*(X+9)), -Y-9, high-8), (max(s*(X+3.01), s*(X+9)), Y+9, high), grey),
                  B(f'edge_{s}', (-X-3, min(s*(Y+3.01), s*(Y+9)), high-8), (X+3, max(s*(Y+3.01), s*(Y+9)), high), grey)]
    for i in range(nx+1):
        x = (i-nx/2)*cell[0]
        parts.append(B(f'x_{i}', (x-.6, -Y+.5, 4.01), (x+.6, Y-.5, inner), purple))
    for j in range(ny+1):
        for i in range(nx):
            x, y = (i-nx/2)*cell[0], (j-ny/2)*cell[1]
            parts.append(B(f'y_{i}_{j}', (x+.61, y-.6, 4.01), (x+cell[0]-.61, y+.6, inner), purple))
    return parts


@K.model
def circuit_board_table():
    t = K.material('grinder_white_top', (.80, .78, .80), .5)
    return [B('table', (-650, -500, -30), (650, 500, 0), t)]
