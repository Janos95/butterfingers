"""Things of the cream desk organizer with things in its drawer."""
from models import kit as K


@K.model
def filled_organizer(knob=.0134):
    """The cream desk organizer with a grey drawer, and in its drawer (part of it) a leaflet, a wrapped make-up sponge, a pink brush and a black compact."""
    from models.furniture import drawer_organizer
    parts, joints = getattr(drawer_organizer, '__wrapped__', drawer_organizer)(knob=knob, tray=(.42, .43, .445))
    d = parts[-1]
    for ob in (K.move(K.box('leaflet', (-.036, -.048, 0), (.036, .048, .0012), K.material('leaflet', (.84, .86, .92), .7)), (-.052, .068, .0059), (0, 0, 8)),
               K.move(K.revolve('sponge',
                                [(0, 0), (.011, .001), (.019, .008), (.021, .018), (.018, .031), (.010, .041), (0, .044)],
                                K.material('organizer_sponge', (.90, .72, .60), .8), 32), (-.058, .083, .0225), (90, 0,
                                25)),
               K.sweep('brush', [(-.018, .092, .0125), (-.002, .072, .0120), (.012, .054, .0115)], K.circle(.0042, 12),
                       K.material('organizer_brush', (.80, .30, .42), .4)),
               K.move(K.extrude('compact', K.rounded_rect((-.034, -.032), (.034, .032), .009, 5), 0, .019,
                                K.material('compact', (.02, .02, .022), .10), .003, 3), (.058, .082, .0059), (0, 0, 6))):
        K.join(d, ob)
    return parts, joints
