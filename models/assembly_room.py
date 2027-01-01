"""A plain closed room with two ceiling lamps for the tasks: without a lamp all pictures are black."""
from models import kit as K


@K.model
def assembly_room(floor=-.75, wall=(.62, .62, .60), ground=(.30, .28, .26), glow=12.):
    """5 x 5 x 2.6 m, table tops at z = 0. Two lamps of 1.2 x .4 m under the ceiling."""
    w, g = K.material('grinder_wall', wall, .9), K.material('grinder_ground', ground, .7)
    l, h = K.material('grinder_lamp', (1., .98, .94), .5, emit=glow), floor+2.6
    B = K.box
    parts = [B('floor', (-2.5, -2.5, floor-.1), (2.5, 2.5, floor), g), B('ceiling', (-2.5, -2.5, h), (2.5, 2.5, h+.1), w),
             B('west', (-2.6, -2.5, floor+.0002), (-2.5, 2.5, h-.0002), w),
             B('east', (2.5, -2.5, floor+.0002), (2.6, 2.5, h-.0002), w),
             B('south', (-2.4998, -2.6, floor+.0002), (2.4998, -2.5, h-.0002), w), B('north', (-2.4998, 2.5, floor+.0002), (2.4998, 2.6, h-.0002), w)]
    return parts+[B(f'lamp_{k}', (x-.6, y-.2, h-.03), (x+.6, y+.2, h-.0005), l) for k, (x, y) in enumerate(((.1, -.9), (-.1, .9)))]
