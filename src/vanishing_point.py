"""
影消点与影消线计算模块
功能：从平行线组计算影消点，进而计算各平面的影消线
"""

import numpy as np
from collections import defaultdict


def line_from_points(p1, p2):
    """
    从两点计算直线的齐次坐标表示

    参数:
        p1, p2: [u, v] 像素坐标的numpy数组

    返回:
        l: [a, b, c] 表示直线 a*u + b*v + c = 0（已归一化）
    """
    # 转为齐次坐标
    p1_h = np.array([p1[0], p1[1], 1.0])
    p2_h = np.array([p2[0], p2[1], 1.0])

    # 叉积得到直线参数 l = p1 × p2
    l = np.cross(p1_h, p2_h)

    # 归一化
    norm = np.linalg.norm(l)
    if norm > 0:
        l = l / norm

    return l


def compute_vanishing_point(parallel_lines):
    """
    用SVD最小二乘法计算一组平行线的影消点

    原理：
        理想情况下，所有平行线应交于同一点vp，即 l_i^T * vp = 0
        堆叠所有直线的齐次坐标成矩阵A，求解 A * vp = 0
        用SVD分解，取最小奇异值对应的右奇异向量作为最优解

    参数:
        parallel_lines: [[p1, p2], [p1, p2], ...]
                       每个元素是两个端点坐标的numpy数组

    返回:
        vp: [u, v, 1] 影消点的齐次坐标
    """
    A = []
    for endpoints in parallel_lines:
        l = line_from_points(endpoints[0], endpoints[1])
        A.append(l)

    A = np.array(A)

    # SVD分解
    U, S, Vt = np.linalg.svd(A)

    # Vt的最后一行（最小奇异值对应的右奇异向量）
    vp = Vt[-1]

    # 归一化使第三分量为1，得到齐次坐标的常规表示
    if abs(vp[2]) > 1e-10:
        vp = vp / vp[2]

    return vp


def compute_all_vanishing_points(lines_dict):
    """
    遍历所有平面和方向，计算影消点和影消线

    参数:
        lines_dict: {平面: {方向: [[p1,p2], ...]}}

    返回:
        vp_dict:  {平面: {方向: 影消点齐次坐标}}
        vp_lines: {平面: 影消线齐次坐标}
    """
    vp_dict = defaultdict(dict)
    vp_lines = {}

    for plane in sorted(lines_dict.keys()):
        directions = lines_dict[plane]
        vps_for_plane = []

        for direction in sorted(directions.keys()):
            line_list = directions[direction]
            vp = compute_vanishing_point(line_list)
            vp_dict[plane][direction] = vp
            vps_for_plane.append(vp)

        # 影消线 = 两个影消点的叉积
        if len(vps_for_plane) >= 2:
            vl = np.cross(vps_for_plane[0], vps_for_plane[1])
            # 归一化
            vl = vl / np.linalg.norm(vl)
            vp_lines[plane] = vl

    # 打印结果
    print(f"\n影消点与影消线计算结果:")
    for plane in sorted(vp_dict.keys()):
        print(f"\n  平面 {plane}:")
        for direction in sorted(vp_dict[plane].keys()):
            vp = vp_dict[plane][direction]
            print(f"    方向 '{direction}' 影消点: ({vp[0]:.2f}, {vp[1]:.2f})")
        if plane in vp_lines:
            vl = vp_lines[plane]
            print(f"    影消线: [{vl[0]:.4f}, {vl[1]:.4f}, {vl[2]:.4f}]")

    return dict(vp_dict), vp_lines