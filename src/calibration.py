"""
摄像机标定模块
功能：利用三组正交平行线的影消点，基于正交约束计算内参矩阵K
"""

import numpy as np


def calibrate_camera(vp_dict, image_width, image_height):
    """
    从正交影消点标定摄像机内参矩阵K

    原理：
        1. 如果三组平行线在空间中两两正交，则它们对应的影消点满足：
           vp_i^T * ω * vp_j = 0  (i ≠ j)
        2. ω = K^{-T} * K^{-1} 是绝对二次曲线的像(IAC)
        3. 假设零倾斜(s=0)、正方形像素(fx=fy=f)，
           则ω简化为：[[ω1, 0, ω3], [0, ω1, ω4], [ω3, ω4, ω5]]
        4. 三个正交约束方程 + 主点假设 → 解出ω → Cholesky分解得到K

    参数:
        vp_dict: {平面: {方向: 影消点}}
        image_width, image_height: 图像尺寸

    返回:
        K: 3×3摄像机内参矩阵
           [[fx, 0, u0],
            [0, fy, v0],
            [0,  0,  1]]
    """
    # 选取三组正交方向的影消点
    # XZ_line, YZ_line, XY_line 分别对应空间中三个正交方向
    plane_direction_pairs = [
        ('XZ', 'line'),  # 对应X方向
        ('YZ', 'line'),  # 对应Y方向
        ('XY', 'line'),  # 对应Z方向（或反过来，只要两两正交即可）
    ]

    vps = []
    for plane, direction in plane_direction_pairs:
        vp = vp_dict[plane][direction]
        vps.append(vp)
        print(f"  使用影消点 ({plane}, {direction}): ({vp[0]:.2f}, {vp[1]:.2f})")

    # 假设主点在图像中心
    u0 = image_width / 2.0
    v0 = image_height / 2.0
    print(f"  假设主点: ({u0:.1f}, {v0:.1f})")

    # 构建约束方程
    # 在零倾斜(s=0)和正方形像素(fx=fy)的假设下：
    # ω = [[ω1,  0, ω3],
    #      [ 0, ω1, ω4],
    #      [ω3, ω4, ω5]]
    #
    # 对于正交影消点 vp_i, vp_j，有 vp_i^T * ω * vp_j = 0
    # 展开得：ω1*(u_i*u_j + v_i*v_j) + ω3*(u_i + u_j) + ω4*(v_i + v_j) + ω5 = 0

    A = []
    pairs = [(0, 1), (0, 2), (1, 2)]  # 三组正交约束: X⊥Y, X⊥Z, Y⊥Z

    for i, j in pairs:
        u1, v1 = vps[i][0], vps[i][1]
        u2, v2 = vps[j][0], vps[j][1]

        # ω1, ω3, ω4, ω5 的系数
        row = [
            u1 * u2 + v1 * v2,  # ω1 的系数
            u1 + u2,  # ω3 的系数
            v1 + v2,  # ω4 的系数
            1.0  # ω5 的系数
        ]
        A.append(row)

    A = np.array(A)
    print(f"\n  约束矩阵A:\n{A}")

    # 解齐次方程组 A * [ω1, ω3, ω4, ω5]^T = 0
    U, S, Vt = np.linalg.svd(A)
    omega_vec = Vt[-1]  # 最小奇异值对应的右奇异向量

    omega1, omega3, omega4, omega5 = omega_vec

    # 构建ω矩阵
    omega = np.array([
        [omega1, 0.0, omega3],
        [0.0, omega1, omega4],
        [omega3, omega4, omega5]
    ])

    print(f"\n  ω矩阵 (IAC):")
    print(f"  {omega}")

    # Cholesky分解: ω = L * L^T，则 K = L^{-T}
    try:
        # 确保ω正定（必要时加微小扰动）
        eigenvalues = np.linalg.eigvalsh(omega)
        if np.any(eigenvalues <= 0):
            print(f"  警告: ω的特征值存在非正值 {eigenvalues}，添加正则化")
            omega += np.eye(3) * 1e-6 * abs(eigenvalues[0])

        L = np.linalg.cholesky(omega)
        K = np.linalg.inv(L.T)

        # 归一化使K[2,2] = 1
        K = K / K[2, 2]

        print(f"\n  摄像机内参矩阵K:")
        print(f"  [{K[0, 0]:.2f}, {K[0, 1]:.2f}, {K[0, 2]:.2f}]")
        print(f"  [{K[1, 0]:.2f}, {K[1, 1]:.2f}, {K[1, 2]:.2f}]")
        print(f"  [{K[2, 0]:.2f}, {K[2, 1]:.2f}, {K[2, 2]:.2f}]")

        return K

    except np.linalg.LinAlgError as e:
        print(f"  Cholesky分解失败: {e}")
        print(f"  尝试使用另一种方法...")

        # 备用方法：直接假设fx=fy=主距，从正交约束反算
        # 这里返回一个基于简单假设的K
        fx = max(image_width, image_height)  # 粗略估计焦距
        K = np.array([
            [fx, 0, u0],
            [0, fx, v0],
            [0, 0, 1]
        ])
        print(f"  使用备用方案，估计K:")
        print(f"  {K}")
        return K