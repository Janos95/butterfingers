"""Desktop multifunction inkjet with its automatic document feeder open."""
from models import kit as K


@K.model
def feeder_printer():
    shell = K.material('charcoal', (.045, .052, .063), .38)
    dark = K.material('slot', (.009, .012, .017), .5)
    deck = K.material('tray', (.083, .106, .14), .4)
    trim = K.material('lip', (.22, .25, .28), .35)
    lcd = K.material('lcd', (.025, .16, .29), .24, emit=.3)
    white = K.material('icons', (.72, .85, .91), .4)
    parts = []

    def box(name, a, b, mat=shell, radius=1):
        ob = K.box(name, [v*.001 for v in a], [v*.001 for v in b], mat, radius*.001, 4)
        parts.append(ob)
        return ob

    box('base', (-355, -152, 0), (36, 152, 46), shell, 9)
    box('drawer', (-294, -157, 8), (-30, -152, 39), deck, 2)
    box('recess', (-346, -117, 46), (28, 148, 130), dark, 4)
    for x in (-370, -16):
        box('pillar', (x, -153, 45), (x+68, 153, 135), shell, 8)
    box('output', (-302, -170, 46), (-16, -113, 51), deck, 2)
    box('scanner', (-370, -157, 129), (52, 157, 167), shell, 8)
    box('rim', (-365, -151, 167), (47, 151, 170), dark)
    box('cover', (-369, -155, 170), (51, 155, 191), shell, 6)
    box('display', (-242, -188, 126), (-80, -155, 186), dark, 5)
    box('touch', (-205, -189, 135), (-118, -188, 176), lcd, .4)
    for x in (-227, -192, -168, -144, -102):
        box('key', (x, -189.3, 153), (x+9, -188, 162), white, .6)
    box('status', (-198, -189.4, 169), (-152, -189, 171), white, .1)

    # The left edge of the page goes 20 mm under the hood to the stop.
    box('bed', (-257, -138, 191), (-119, 138, 202), deck, .7)
    box('feed', (-369, -147, 191), (-240, 147, 237), shell, 9)
    box('stop', (-247, -130, 201), (-240, 130, 220), dark)
    box('hood', (-271, -141, 213), (-220, 141, 237), shell, 4)
    box('trim', (-222, -130, 217), (-219, 130, 221), trim, .8)
    for y in (-119, 113):
        box('guide', (-235, y, 202), (-133, y+6, 216), trim, 1.4)
        box('tab', (-189, y, 215), (-162, y+6, 220), deck, 1.4)
    K.move(box('extension', (-1, -137, -5), (145, 137, 0), deck, .9),
           (-.120, 0, .202), (0, -13, 0))
    return parts
