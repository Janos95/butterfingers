"""Place a dish that starts in the hand."""
import numpy as np

from engine.compile import mat_quat, quat_mat
from tools.run import SIMS


def rim_hold(name, down, a, rim, slope, low, grip, turn=0.):
    """A round `rim_dish` between the jaws, `grip` from its edge. Returns where it is when the hand is `down`, and what turns
    something at p, turned by yaw, in the dish's own frame then into its place at the start. The fingers point past the dish's
    middle by `turn` degrees: it then lies that much further round to the left."""
    goals = np.load(SIMS/name/f'{name}.npz')['source_goals'][:, 0]
    start, end = goals[0], goals[round(down*100)]
    R0, R1, s = quat_mat(start[3:7]), quat_mat(end[3:7]), np.arctan(slope)
    n = R1[:, 0]*np.sign(R1[2, 0])                       # across the rim, upwards
    out = R1[:, 2]-R1[:, 2] @ n*n                        # along the rim, from the plate's middle to the palm
    out /= np.linalg.norm(out)
    w = np.radians(turn)
    out = np.cos(w)*out+np.sin(w)*np.cross(n, out)
    r, z = np.cos(s)*out-np.sin(s)*n, np.sin(s)*out+np.cos(s)*n
    x = np.array([1, 0, 0])-z[0]*z                       # turned like the table
    x /= np.linalg.norm(x)
    dish = np.column_stack([x, np.cross(z, x), z])
    middle = end[:3]-r*(a-grip)-z*(low+slope*(rim-grip))

    def held(p=(0, 0, 0), yaw=0.):
        c, q = np.cos(np.radians(yaw)), np.sin(np.radians(yaw))
        turn = R0 @ R1.T
        return dict(at=(turn @ (middle+dish @ np.array(p, float)-end[:3])+start[:3]).tolist(),
                    quat=mat_quat(turn @ dish @ [[c, -q, 0], [q, c, 0], [0, 0, 1]]).tolist())
    return middle, held
