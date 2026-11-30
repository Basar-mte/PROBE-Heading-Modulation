"""Vectorised quaternion and rotation utilities. Leading axis is the batch."""
import numpy as np


def quat_mul(q, r):
    w0, x0, y0, z0 = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    w1, x1, y1, z1 = r[:, 0], r[:, 1], r[:, 2], r[:, 3]
    return np.stack([
        w0 * w1 - x0 * x1 - y0 * y1 - z0 * z1,
        w0 * x1 + x0 * w1 + y0 * z1 - z0 * y1,
        w0 * y1 - x0 * z1 + y0 * w1 + z0 * x1,
        w0 * z1 + x0 * y1 - y0 * x1 + z0 * w1,
    ], axis=1)


def quat_normalize(q):
    return q / np.linalg.norm(q, axis=1, keepdims=True)


def quat_to_rot(q):
    """Body-to-world rotation matrices, shape (N, 3, 3)."""
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    R = np.empty((q.shape[0], 3, 3))
    R[:, 0, 0] = 1 - 2 * (y * y + z * z)
    R[:, 0, 1] = 2 * (x * y - w * z)
    R[:, 0, 2] = 2 * (x * z + w * y)
    R[:, 1, 0] = 2 * (x * y + w * z)
    R[:, 1, 1] = 1 - 2 * (x * x + z * z)
    R[:, 1, 2] = 2 * (y * z - w * x)
    R[:, 2, 0] = 2 * (x * z - w * y)
    R[:, 2, 1] = 2 * (y * z + w * x)
    R[:, 2, 2] = 1 - 2 * (x * x + y * y)
    return R


def quat_deriv(q, omega):
    """dq/dt = 0.5 q (x) [0, omega_body]."""
    zero = np.zeros((q.shape[0], 1))
    return 0.5 * quat_mul(q, np.concatenate([zero, omega], axis=1))


def rot_to_euler(R):
    """ZYX Euler angles (roll, pitch, yaw) from body-to-world R."""
    yaw = np.arctan2(R[:, 1, 0], R[:, 0, 0])
    pitch = -np.arcsin(np.clip(R[:, 2, 0], -1.0, 1.0))
    roll = np.arctan2(R[:, 2, 1], R[:, 2, 2])
    return roll, pitch, yaw


def euler_to_rot(roll, pitch, yaw):
    cr, sr = np.cos(roll), np.sin(roll)
    cp, sp = np.cos(pitch), np.sin(pitch)
    cy, sy = np.cos(yaw), np.sin(yaw)
    R = np.empty((roll.shape[0], 3, 3))
    R[:, 0, 0] = cy * cp
    R[:, 0, 1] = cy * sp * sr - sy * cr
    R[:, 0, 2] = cy * sp * cr + sy * sr
    R[:, 1, 0] = sy * cp
    R[:, 1, 1] = sy * sp * sr + cy * cr
    R[:, 1, 2] = sy * sp * cr - cy * sr
    R[:, 2, 0] = -sp
    R[:, 2, 1] = cp * sr
    R[:, 2, 2] = cp * cr
    return R


def rot_to_quat(R):
    """Shepperd's method, vectorised."""
    N = R.shape[0]
    q = np.empty((N, 4))
    t = np.trace(R, axis1=1, axis2=2)
    for i in range(N):
        Ri = R[i]
        if t[i] > 0:
            s = np.sqrt(t[i] + 1.0) * 2
            q[i] = [0.25 * s, (Ri[2, 1] - Ri[1, 2]) / s, (Ri[0, 2] - Ri[2, 0]) / s, (Ri[1, 0] - Ri[0, 1]) / s]
        elif Ri[0, 0] > Ri[1, 1] and Ri[0, 0] > Ri[2, 2]:
            s = np.sqrt(1.0 + Ri[0, 0] - Ri[1, 1] - Ri[2, 2]) * 2
            q[i] = [(Ri[2, 1] - Ri[1, 2]) / s, 0.25 * s, (Ri[0, 1] + Ri[1, 0]) / s, (Ri[0, 2] + Ri[2, 0]) / s]
        elif Ri[1, 1] > Ri[2, 2]:
            s = np.sqrt(1.0 + Ri[1, 1] - Ri[0, 0] - Ri[2, 2]) * 2
            q[i] = [(Ri[0, 2] - Ri[2, 0]) / s, (Ri[0, 1] + Ri[1, 0]) / s, 0.25 * s, (Ri[1, 2] + Ri[2, 1]) / s]
        else:
            s = np.sqrt(1.0 + Ri[2, 2] - Ri[0, 0] - Ri[1, 1]) * 2
            q[i] = [(Ri[1, 0] - Ri[0, 1]) / s, (Ri[0, 2] + Ri[2, 0]) / s, (Ri[1, 2] + Ri[2, 1]) / s, 0.25 * s]
    return quat_normalize(q)


def vee(M):
    """Inverse hat map for a batch of skew matrices, shape (N, 3)."""
    return np.stack([M[:, 2, 1], M[:, 0, 2], M[:, 1, 0]], axis=1)


def hat(v):
    N = v.shape[0]
    M = np.zeros((N, 3, 3))
    M[:, 0, 1] = -v[:, 2]
    M[:, 0, 2] = v[:, 1]
    M[:, 1, 0] = v[:, 2]
    M[:, 1, 2] = -v[:, 0]
    M[:, 2, 0] = -v[:, 1]
    M[:, 2, 1] = v[:, 0]
    return M


def rot2(psi):
    """Planar rotation matrices (N, 2, 2)."""
    c, s = np.cos(psi), np.sin(psi)
    R = np.empty((psi.shape[0], 2, 2))
    R[:, 0, 0] = c
    R[:, 0, 1] = -s
    R[:, 1, 0] = s
    R[:, 1, 1] = c
    return R


def rot_from_z_yaw(b3, psi):
    """Desired rotation from a desired body-z axis and a heading angle."""
    b1c = np.stack([np.cos(psi), np.sin(psi), np.zeros_like(psi)], axis=1)
    b2 = np.cross(b3, b1c)
    b2 = b2 / np.maximum(np.linalg.norm(b2, axis=1, keepdims=True), 1e-9)
    b1 = np.cross(b2, b3)
    return np.stack([b1, b2, b3], axis=2)


def wrap_angle(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def mT(A):
    return np.swapaxes(A, 1, 2)


def mv(A, v):
    """Batched matrix-vector product."""
    return np.einsum("nij,nj->ni", A, v)


def mTv(A, v):
    """Batched transpose-matrix vector product A^T v."""
    return np.einsum("nji,nj->ni", A, v)
