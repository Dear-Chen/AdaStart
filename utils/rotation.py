import numpy as np
from scipy.spatial.transform import Rotation as R


def axis_angle_to_matrix(axis_angle, degrees=False):
    """
    axis_angle: tensor of shape [..., 3]
    returns: rotation matrix of shape [..., 3, 3]
    """
    # 使用 scipy（训练时可用 torch 别的库替代）
    shape = axis_angle.shape[:-1]
    rot = R.from_rotvec(axis_angle.reshape(-1, 3), degrees=degrees)
    matrix = rot.as_matrix()  # (N, 3, 3)
    return matrix.reshape(*shape, 3, 3)


def euler_to_matrix(euler, degrees=False):
    """
    axis_angle: tensor of shape [..., 3]
    returns: rotation matrix of shape [..., 3, 3]
    """
    # 使用 scipy（训练时可用 torch 别的库替代）
    shape = euler.shape[:-1]
    rot = R.from_euler('xyz', euler.reshape(-1, 3), degrees=degrees)
    matrix = rot.as_matrix()  # (N, 3, 3)
    return matrix.reshape(*shape, 3, 3)


def axis_angle_to_quat(axis_angle, degrees=False):
    """
    axis_angle: tensor of shape [..., 3]
    returns: quat of shape [..., 4]
    """
    shape = axis_angle.shape[:-1]
    rot = R.from_rotvec(axis_angle.reshape(-1, 3), degrees=degrees)
    quat = rot.as_quat()  # (N, 3)
    return quat.reshape(*shape, 4)


def euler_to_quat(euler, degrees=False):
    """
    euler: tensor of shape [..., 3]
    returns: quat of shape [..., 4]
    """
    shape = euler.shape[:-1]
    rot = R.from_euler('xyz', euler.reshape(-1, 3), degrees=degrees)
    quat = rot.as_quat()  # (N, 3)
    return quat.reshape(*shape, 4)


def matrix_to_rotation_6d(matrix):
    """
    matrix: [..., 3, 3]
    returns: 6D rotation: [..., 6]
    """
    return np.concatenate([matrix[..., 0], matrix[..., 1]], axis=-1)  # 取第0列和第1列


def axis_angle_to_rotation_6d(axis_angle, degrees=False):
    # 组合：axis_angle → 6D

    # 转为 rotation matrix
    matrix = axis_angle_to_matrix(axis_angle, degrees=degrees)
    # 提取前两列
    r6d = matrix_to_rotation_6d(matrix)
    return r6d  # shape: [..., 6]


def euler_to_rotation_6d(euler, degrees=False):
    # 组合：euler → 6D

    # 转为 rotation matrix
    matrix = euler_to_matrix(euler, degrees=degrees)
    # 提取前两列
    r6d = matrix_to_rotation_6d(matrix)
    return r6d  # shape: [..., 6]


def rotation_6d_to_matrix(r6d):
    """
    将 6D 旋转表示转换为 3x3 旋转矩阵
    r6d: array of shape [..., 6]
    returns: array of shape [..., 3, 3]
    """
    # 分割为两个向量 a1, a2（对应旋转矩阵前两列）
    a1 = r6d[..., :3]  # 第一列（x-axis）
    a2 = r6d[..., 3:]  # 第二列（y-axis）

    # 正交化：Gram-Schmidt
    b1 = a1 / np.linalg.norm(a1, axis=-1, keepdims=True)  # 单位化
    b2 = a2 - np.sum(b1 * a2, axis=-1, keepdims=True) * b1  # 去除 b1 方向分量
    b2 = b2 / np.linalg.norm(b2, axis=-1, keepdims=True)  # 单位化
    b3 = np.cross(b1, b2, axis=-1)  # 第三列 z-axis

    # 组合成旋转矩阵 [b1, b2, b3]
    matrix = np.stack([b1, b2, b3], axis=-1)  # 注意：stack 在最后一维 → [..., 3, 3]
    return matrix


def matrix_to_axis_angle(matrix, degrees=False):
    """
    matrix: [..., 3, 3]
    """
    rot = R.from_matrix(matrix)
    return rot.as_rotvec(degrees=degrees)


def matrix_to_euler(matrix, degrees=False):
    """
    matrix: [..., 3, 3]
    """
    rot = R.from_matrix(matrix)
    return rot.as_euler('xyz', degrees=degrees)


def rotation_6d_to_axis_angle(rotation_6d, degrees=False):
    matrix = rotation_6d_to_matrix(rotation_6d)
    axis_angle = matrix_to_axis_angle(matrix, degrees=degrees)
    return axis_angle


def rotation_6d_to_euler(rotation_6d, degrees=False):
    matrix = rotation_6d_to_matrix(rotation_6d)
    euler = matrix_to_euler(matrix, degrees=degrees)
    return euler


if __name__ == '__main__':
    rotvec = np.random.uniform(0.1 * np.pi, 0.95 * np.pi, size=(1000, 3))
    r6d = axis_angle_to_rotation_6d(rotvec)
    axis_angle = rotation_6d_to_axis_angle(r6d)
    new_r6d = axis_angle_to_rotation_6d(axis_angle)
    new_axis_angle = rotation_6d_to_axis_angle(new_r6d)
    diff = axis_angle - new_axis_angle
    print(r6d)
