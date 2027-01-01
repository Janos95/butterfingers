"""Loose wipes packet. Dimensions in metres, origin on the table."""
from models import kit as K


@K.model
def wipe_dispenser():
    white = K.material('pearl_wrap', (.82, .86, .90), .38)
    blue = K.material('indigo_lid', (.065, .052, .40), .34)
    ink = K.material('soft_print', (.68, .78, .98), .46)
    # Compressed lower stack inside the pillow pack. Leave space for the top fold.
    pack = K.box('stack', (-.077, -.050, 0), (.077, .050, .018), white, .008, 2)
    shell = K.box('wrapper', (-.076, -.049, .010), (.076, .049, .030), white, .009, 2)
    K.cut(shell, K.box('inside', (-.070, -.041, .008), (.070, .041, .028), white, .004, 1))
    hole = K.rounded_rect((-.029, -.022), (.029, .022), .008, 2)
    K.cut(shell, K.extrude('mouth', hole, .025, .035, white))
    rim = K.extrude('rim', K.oval(0, 0, .046, .034, .034, 2.7, 24), .0298, .033, blue)
    K.cut(rim, K.extrude('cut', K.rounded_rect((-.037, -.026), (.037, .026), .012, 3), .028, .034, blue))
    lug = K.move(K.revolve('lug', [(0, -.019), (.003, -.019), (.003, .019), (0, .019)], blue, 10),
                 (0, .034, .035), (0, 90, 0))
    lid = K.extrude('lid', K.oval(0, -.034, .047, .036, .034, 2.7, 24), -.0015, .0015, blue, .0007, 1)
    K.join(lid, K.extrude('lip', K.rounded_rect((-.015, -.080), (.015, -.064), .005, 2), -.001, .0015, blue, .0005, 1))
    for i, w in enumerate((.022, .014, .010)):
        y = -.033-i*.006
        K.join(lid, K.box('print', (-w, y, .0014), (w, y+.0028, .0017), ink))
    return [pack, shell, rim, lug, lid], {'lid': K.hinged(lid, (0, .034, .037), (0., 2.10), axis=(-1., 0., 0.))}
