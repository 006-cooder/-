"""
单视图三维重建 - 主程序
基于影消点与影消线从单张图像恢复场景几何信息

流程：
    步骤1: 加载Labelme JSON数据 → 提取平行线和交点
    步骤2: 计算影消点和影消线
    步骤3: 摄像机标定 → 求内参矩阵K
    步骤4: 恢复平面法向量
    步骤5: 计算平面距离d（λ=1）
"""

import sys
import os

# ===== 先设置路径 =====
# 将src目录加入Python搜索路径，必须在import自定义模块之前
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

# ===== 导入自定义模块（所有import放在文件顶部）=====
from data_loader import load_labelme_json
from vanishing_point import compute_all_vanishing_points
from calibration import calibrate_camera
from normals import compute_normals
from depth import compute_depths


def main():
    """主函数：执行完整的单视图重建流程"""

    # ===== 配置 =====
    # 数据文件路径
    data_dir = os.path.join(os.path.dirname(__file__), 'data')
    json_path = os.path.join(data_dir, 'chessboard_line.json')

    # 图像尺寸
    image_width = 404
    image_height = 404

    # ===== 执行重建流程 =====
    print("=" * 60)
    print("  单视图三维重建 - 基于影消点与影消线")
    print("=" * 60)

    # --- 步骤1：加载数据 ---
    print(f"\n{'='*60}")
    print(f"  步骤1：加载Labelme JSON数据")
    print(f"{'='*60}")
    lines_dict, intersection = load_labelme_json(json_path)

    if intersection is None:
        print("错误：未找到公共交点(intersection)，请检查JSON文件")
        return None

    # --- 步骤2：计算影消点和影消线 ---
    print(f"\n{'='*60}")
    print(f"  步骤2：计算影消点和影消线")
    print(f"{'='*60}")
    vp_dict, vp_lines = compute_all_vanishing_points(lines_dict)

    # --- 步骤3：摄像机标定 ---
    print(f"\n{'='*60}")
    print(f"  步骤3：摄像机标定（从正交影消点求K）")
    print(f"{'='*60}")
    K = calibrate_camera(vp_dict, image_width, image_height)

    # --- 步骤4：恢复法向量 ---
    print(f"\n{'='*60}")
    print(f"  步骤4：从影消线恢复平面法向量")
    print(f"{'='*60}")
    normals = compute_normals(vp_lines, K)

    # --- 步骤5：计算深度 ---
    print(f"\n{'='*60}")
    print(f"  步骤5：计算平面距离d（λ=1）")
    print(f"{'='*60}")
    depths = compute_depths(normals, intersection, K)

    # ===== 结果汇总 =====
    print(f"\n{'='*60}")
    print(f"  最终结果汇总")
    print(f"{'='*60}")

    print(f"\n  摄像机内参矩阵 K:")
    print(f"  ┌{'─'*30}┐")
    print(f"  │ fx={K[0,0]:8.2f}  s={K[0,1]:8.2f}  u0={K[0,2]:8.2f} │")
    print(f"  │ fy={K[1,1]:8.2f}  v0={K[1,2]:8.2f}                 │")
    print(f"  └{'─'*30}┘")

    print(f"\n  平面法向量（单位向量）:")
    for plane in sorted(normals.keys()):
        n = normals[plane]
        print(f"    {plane}: [{n[0]:8.4f}, {n[1]:8.4f}, {n[2]:8.4f}]")

    print(f"\n  平面距离 d（λ=1时的相对尺度）:")
    for plane in sorted(depths.keys()):
        d = depths[plane]
        print(f"    {plane}: d = {d:.4f}")

    print(f"\n{'='*60}")
    print(f"  重建完成！")
    print(f"{'='*60}")

    return K, normals, depths, vp_dict, vp_lines


if __name__ == "__main__":
    results = main()