from scipy.spatial.transform import Rotation as R
import numpy as np

def quat_delta_log(q_t, q_t_1):
    """
    q: [qw, qx, qy, qz]
    return: (3,) rotation vector
    """
    R_t = R.from_quat([q_t[1], q_t[2], q_t[3], q_t[0]])
    R_prev = R.from_quat([q_t_1[1], q_t_1[2], q_t_1[3], q_t_1[0]])

    R_delta = R_t * R_prev.inv()
    return R_delta.as_rotvec()   # axis * angle

def compute_action(state_t, state_t_1):
    action = np.zeros_like(state_t)

    # ---------- 1. 直接相减 ----------
    # base + waist + head
    action[0:8] = state_t[0:8] - state_t_1[0:8]

    # right hand position
    action[8:11] = state_t[8:11] - state_t_1[8:11]

    # left hand position
    action[15:18] = state_t[15:18] - state_t_1[15:18]

    # ---------- 2. quaternion（SO(3)） ----------
    # right hand
    action[11:14] = quat_delta_log(
        state_t[11:15],
        state_t_1[11:15],
    )

    # left hand
    action[18:21] = quat_delta_log(
        state_t[18:22],
        state_t_1[18:22],
    )

    return action
