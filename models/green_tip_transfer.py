"""Large disposable pipette tips and the open 28-place box in RH20T task 204."""
from models import kit as K
from models.pipette_rack import _tray


@K.model
def macro_tip():
    """Hollow polypropylene tip. The shoulder at z=0 rests on the grid."""
    plastic = K.material('macro_frost', (.88, .95, .96), .31, clear=.55)
    profile = [(1.25, -89), (4.8, -31), (6.1, -12), (6.1, 0),
               (8, 0), (8, 18), (7.8, 18.4), (6.8, 18.4), (6.8, 1.2),
               (5.3, .5), (5.3, -12), (4, -31), (.7, -89)]
    return [K.revolve('tip', [(r/1000, z/1000) for r, z in profile], plastic, 16)]


@K.model
def green_well_box():
    """7 x 4 square wells at 19 mm pitch. Lid folded out to -y."""
    clear = K.material('well_frost', (.89, .93, .97), .35, clear=.68)
    green = K.material('well_green', (.07, .60, .28), .36, clear=.18)
    box = _tray('box', (-.071, -.043, 0), (.071, .043, .091), .002, clear)
    plate = K.extrude('grid', K.rounded_rect((-.069, -.041), (.069, .041), .004, 4), .090, .103, green)
    holes = [K.move(K.box('hole', (-.007, -.007, .08), (.007, .007, .11), green),
                    ((i-3)*.019, (j-1.5)*.019, 0)) for i in range(7) for j in range(4)]
    K.cut(plate, K.group('holes', holes))
    lid = _tray('lid', (-.071, -.086, -.034), (.071, 0, 0), .0018, clear)
    K.move(lid, (0, -.045, .090), (33, 0, 0))
    hinges = [K.box(f'hinge{i}', (x-.013, -.047, .087), (x+.013, -.042, .091), clear, .0007, 1)
              for i, x in enumerate((-.04, .04))]
    return [box, plate, lid, *hinges]
