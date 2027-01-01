"""(WEIRD long tables, office kitchen counter, hallway drawer counter, window counter)."""

from models import kit as K


@K.model
def toaster_bowl(r=.074, foot=.044, height=.062, wall=.0035, rgb=(.16, .24, .68), rim_rgb=None):
    """Smooth plastic kitchen bowl with rolled rim (dense mesh for clean rim contact)."""
    mat = K.material(f'wb_{rgb[0]:.2f}_{rgb[1]:.2f}_{rgb[2]:.2f}', rgb, .32)
    prof = [
        (0., 0.), (foot, 0.), (foot + .006, .005),
        (.5 * (foot + r) + .006, .40 * height),
        (r - .004, .82 * height), (r, height - .004), (r - .001, height),
        (r - wall, height), (r - wall - .003, .82 * height),
        (.5 * (foot + r) - wall + .004, .40 * height),
        (foot - wall, .006), (0., .005),
    ]
    ob = K.revolve('bowl', prof, mat, 48)
    if rim_rgb:
        rmat = K.material(f'wbr_{rim_rgb[0]:.2f}_{rim_rgb[1]:.2f}_{rim_rgb[2]:.2f}', rim_rgb, .32)
        K.paint(ob, rmat, lambda c, n: c.z > .65 * height)
    return [ob]
