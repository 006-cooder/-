"""
深度恢复模块
功能：在公共交点处设λ=1，计算各平面到摄像机中心的距离
"""

import numpy as np


def compute_depths(normals, intersection, K):
    """
    计算各场景平面到摄像机中心的距离d

    原理：
        1. 图像点x的反投影方向：r = K^{-1} * x / ||K^{-1} * x||
        2. 空间点坐标：X = λ * r
        3. 平面方程：n^T * X = d
        4. 代入得：d = n^T * (λ * r)
        5. 设λ=1（将公共交点的深度作为尺度基准），则：
           d = n^T * r = n^T * (K^{-1} * x / ||K^{-1} * x||)

    参数:
        normals: {平面: 单位法向量}
        intersection: 公共交点像素坐标 [u, v]
        K: 3×3摄像机内参矩阵

    返回:
        depths: {平面: 距离d}
    """
    # 公共交点的齐次坐标
    x = np.array([intersection[0], intersection[1], 1.0])

    # 计算反投影方向 r = K^{-1} * x / ||K^{-1} * x||
    K_inv = np.linalg.inv(K)
    r = K_inv @ x
    r_norm = np.linalg.norm(r)
    r = r / r_norm

    print(f"\n深度计算结果 (λ=1, 即公共交点深度设为1):")
    print(f"  公共交点像素坐标: ({intersection[0]:.2f}, {intersection[1]:.2f})")
    print(f"  反投影方向 r: [{r[0]:.4f}, {r[1]:.4f}, {r[2]:.4f}]")

    depths = {}

    for plane in sorted(normals.keys()):
        n = normals[plane]

        # d = n^T * r
        d = np.dot(n, r)

        # 距离d应为正值
        # 如果为负，可能需要调整法向量方向
        depths[plane] = d
        print(f"  平面 {plane}: d = {d:.4f}")

    print(f"\n  说明: 这些d值是相对于公共交点深度λ=1的尺度下的结果。")
    print(f"  实际场景的绝对尺度需要额外的先验信息才能确定。")

    return depths