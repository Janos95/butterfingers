"""The scene shared by the sims from DROID's TRI kitchen of 6 November 2023: an island with an open drawer, the arm on its rolling table.

Between recordings the arm's table was rolled and raised or lowered by up to 5 cm, its two cameras with it, so every recording has its own place of the island.
DROID's calibration is good for camera 1 (the arm's outline lies on the real arm within 1 px) but turned by 1.2 degrees and 8 mm off for camera 2, which puts
the drawer 12 mm beside the place where the hand really closed on things in it. So camera 2, the wrist camera's mount, the shape of the island and its place in each recording were
fitted together to corners of the island in both room cameras, to twelve tools seen by them and by the moving wrist camera, and to the arm in camera 2; what is
left is mostly under 3 px in the room and 5 px at the wrist. The recorded .npz files of these sims were written with this camera and the slopes below.
The world is level, the arm leans.

The drawer stands at its stop and does not move by a pixel in any of them, though things are pulled out of it and the hand brushes it, so its slide holds here with 8 N.
That is a guess; the .05 N of push_drawer were measured while it rolled, half shut."""
import numpy as np

from engine.compile import mat_quat, quat_mat
from models.scenes.robot_views import arm, base, views

TOP = .0950                                              # the island's top in its own frame; see models/kitchen_island.py
CAM2 = [.27295, -.53788, .45608, .848213, -.112498, .073561, -.512316]   # camera 2 -> base as fitted, in the recordings of 10:45 to 11:10
WRIST = [.03646, -.07523, .13372, -.006722, .983782, .179228, -.002281], 366.6, 0.   # as TRI in models/scenes/robot_views.py, turned by 2.5 degrees
#                  island in the level world          yaw    slopes            contents    tray moved
KITCHEN = dict(
    spoon_in_drawer=([.7247, -.2363, -.0426], 4.18, (.0411, -.0125), 'spoon', 0.),
    spatula_in_drawer=([.7338, -.2395, -.0037], 3.98, (.0633, -.0069), 'spatula', .010),
)
# In those of 11:26 and 11:27 camera 2 stood elsewhere and camera 1 had been turned by .9 degrees; both fitted again, the arm at rest within 1-6 px in them.
LATE = [.49642, .36166, .52526, -.011294, .933353, -.358193, -.02055], [.19189, -.60998, .44882, .806767, -.294794, .209524, -.46725]
TRAVEL = .4065                                           # how far the drawer is open


class Kitchen:
    def __init__(self, name):
        self.name = name
        self.at, yaw, _, self.which, self.dy = KITCHEN[name]
        self.travel = TRAVEL
        self.yaw, a = yaw, np.radians(yaw)
        self.r = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])

    def put(self, at, quat=(0, 0, 0, 1), drawer=False):
        """at and quat of an object given in the island's frame, or in the open drawer's."""
        p = np.array(at, float)-[self.travel if drawer else 0, 0, 0]
        return dict(at=(self.r @ p+self.at).round(5).tolist(), quat=mat_quat(self.r @ quat_mat(np.array(quat, float)/np.linalg.norm(quat))).round(6).tolist())

    def lie(self, a, b, roll=0., drawer=False):
        """A long thing (its handle's end at 0, its tip along +x) from a towards b."""
        x = np.subtract(b, a)/np.linalg.norm(np.subtract(b, a))
        y = np.cross([0, 0, 1], x)
        y /= np.linalg.norm(y)
        z = np.cross(x, y)
        c, s = np.cos(np.radians(roll)), np.sin(np.radians(roll))
        return self.put(a, mat_quat(np.stack([x, c*y+s*z, c*z-s*y], 1)), drawer)

    def scene(self, title, grip, things):
        return dict(title=title, task=self.name, exposure=.4, arm=arm(grip, WRIST), views=views(self.name), objects=[
            dict(name='island', model=('drawer_island', dict(which=self.which, travel=self.travel, dy=self.dy)), at=self.at, yaw=self.yaw, joints={'drawer': dict(mass=6., damping=2.2, friction=8., mu=.35)}),
            dict(name='counter', model=('kitchen_island_counter', dict(which=self.which)), at=self.at, yaw=self.yaw),
            *things,
            dict(name='stand', model=('robot_stand', dict(ground=round(self.at[2]-.6896, 4))), at=[0, 0, 0], quat=mat_quat(base(self.name)[0]).tolist()),
            dict(name='room', model='old_kitchen', at=[0, 0, self.at[2]+.0148], yaw=self.yaw)])

    def seen(self, r, body, i=-1):
        """Points of a body in the island's frame."""
        return (r.points(body, i=i)-self.at) @ self.r

    def in_drawer(self, r, body):
        """Wholly between the drawer's boards, wherever the drawer stands."""
        x, y, z = (self.seen(r, body)+[r.angle('island/drawer'), 0, 0]).T
        return x.min() > .016 and x.max() < .521 and y.min() > -.375 and y.max() < .374 and z.min() > -.090 and z.max() < .016

    def on_top(self, r, body, high=.06):
        """Wholly over the island's top and touching it or something that lies there."""
        x, y, z = self.seen(r, body).T
        return x.min() > -.032 and x.max() < .600 and y.min() > -.527 and y.max() < .5215 and TOP-.003 < z.min() < TOP+.012 and z.max() < TOP+high


def clear(r, body):
    return np.linalg.norm(r.points(body)-r.frame('hand')[1], axis=1).min()
