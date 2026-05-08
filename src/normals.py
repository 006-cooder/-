"""
法向量恢复模块
功能：根据影消线和摄像机内参计算各平面法向量
"""

import numpy as np


def compute_normals(vp_lines, K):
    """
    从影消线恢复各平面的三维法向量

    原理：
        影消线 l_v 与平面法向量 n 的关系为：l_v ~ K^{-T} * n
        反解得到：n ~ K^T * l_v
        再归一化得到单位法向量

    参数:
        vp_lines: {平面: 影消线齐次坐标}
        K: 3×3摄像机内参矩阵

    返回:
        normals: {平面: 单位法向量 [nx, ny, nz]}
    """
    normals = {}

    print(f"\n法向量计算结果:")

    for plane in sorted(vp_lines.keys()):
        vl = vp_lines[plane]

        # n = K^T * l_v
        n = K.T @ vl

        # 归一化为单位向量
        n_norm = np.linalg.norm(n)
        if n_norm > 1e-10:
            n = n / n_norm

        # 确保法向量指向摄像机方向（n_z > 0，即指向摄像机前方）
        # 如果n_z < 0，则取反方向
        # 注意：这里的符号约定取决于坐标系定义
        if n[2] < 0:
            n = -n

        normals[plane] = n
        print(f"  平面 {plane}: n = [{n[0]:.4f}, {n[1]:.4f}, {n[2]:.4f}]")

    # 验证三个法向量是否两两正交
    plane_names = sorted(normals.keys())
    if len(plane_names) == 3:
        print(f"\n  法向量正交性验证（理想情况应接近0）:")
        for i in range(3):
            for j in range(i + 1, 3):
                dot = np.dot(normals[plane_names[i]], normals[plane_names[j]])
                print(f"    {plane_names[i]} · {plane_names[j]} = {dot:.6f}")

    return normals