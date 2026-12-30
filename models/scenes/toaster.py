"""The steel toaster in the WEIRD kitchen."""

from models.scenes.robot_views import arm, views
from engine.materials import loose, slide

# ---- the steel toaster with two levers (right_toaster_lever)
COUNTER, YAW_K, EDGE = .083, -90., .315                  # its top, its direction, its front edge


def in_kitchen(x, y, z=0.):
    """x to the right along the kitchen's front, y to the wall, z above the counter."""
    return [EDGE+y, -x, COUNTER+z]


def toaster_scene(name, title):
    at = in_kitchen
    return dict(
        title=title, task=name, exposure=1.6, arm=dict(arm(), hand=('robotiq_hand', dict(grip=.001, full=True, points=.005))), real={f"toaster/{name.split('_')[1]}": .064},
        objects=[
            dict(name='kitchen', model='sponge_sink_kitchen', at=at(0, 0), yaw=YAW_K),
            dict(name='toaster', model='two_lever_toaster', at=at(-.172, .347), yaw=YAW_K, joints=dict(
                left=dict(slide(.030, q0=.064), friction=2.),
                right=dict(slide(.030), friction=.18, stiffness=24., rest=-.030))),
            dict(name='rack', model='wooden_rack', at=at(.060, .325), yaw=YAW_K),
            dict(name='salt', model=('glass_grinder', dict(kind='salt')), at=at(.284, .427, .0063), yaw=50),
            dict(name='creamer', model=('round_shaker', dict(kind='blue')), at=at(.190, .395, .0063)),
            dict(name='sugar', model='round_shaker', at=at(.098, .390, .0063)),
            dict(name='tumbler', model='sponge_tumbler', at=at(.071, .237, .0003), **loose('metal', .30)),
            dict(name='cup', model='sponge_cup', at=at(-.352, .333, .0003), **loose('plastic', .06)),
            dict(name='soap', model=('clear_bottle', dict(kind='soap')), at=at(-.416, .443, .0003), yaw=YAW_K),
            dict(name='sponge', model='sponge', at=at(-.445, .262, .0033), yaw=-38),
            dict(name='stand', model=('robot_stand', dict(ground=-.8308)), at=[0, 0, 0]),
        ],
        then=dict(seconds=.5, move=(0, 0, 0)), views=views(name),
        work=[[.505, .018, .20]])                      # both wait at the same place, over the middle of the recorded way: over the toaster itself the arm would stand in the wall cupboard
