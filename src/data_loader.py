"""
数据加载模块
功能：解析Labelme JSON文件，提取平行线分组和平面交点
"""

import json
import numpy as np
from collections import defaultdict


def load_labelme_json(json_path):
    """
    加载Labelme标注的JSON文件

    参数:
        json_path: JSON文件路径

    返回:
        lines_dict: {平面名: {方向名: [线列表]}}
            例如: {'XZ': {'line': [[[u1,v1],[u2,v2]], ...],
                          "line'": [[[u1,v1],[u2,v2]], ...]},
                   'YZ': {...},
                   'XY': {...}}
        intersection: 公共交点坐标 [u, v] 的numpy数组
    """
    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    # 存储结构: {平面: {方向: [[p1, p2], [p1, p2], ...]}}
    lines_dict = defaultdict(lambda: defaultdict(list))
    intersection = None

    for shape in data['shapes']:
        label = shape['label']
        shape_type = shape['shape_type']
        points = np.array(shape['points'], dtype=np.float64)

        if label == 'intersection' and shape_type == 'point':
            # 提取公共交点（point类型只有一个点）
            intersection = points[0]  # [u, v]

        elif shape_type == 'line':
            if '_' in label:
                # 解析标签: "XZ_line"  -> plane="XZ", direction="line"
                #          "XZ_line'" -> plane="XZ", direction="line'"
                # 从第一个下划线处分割
                underscore_idx = label.find('_')
                plane = label[:underscore_idx]  # "XZ"
                direction = label[underscore_idx + 1:]  # "line" 或 "line'"

                # 存储该线段（两个端点）
                lines_dict[plane][direction].append(points)

    # 打印统计信息
    print(f"数据加载完成:")
    print(f"  图像路径: {data.get('imagePath', 'unknown')}")
    print(f"  图像尺寸: {data.get('imageWidth', '?')} × {data.get('imageHeight', '?')}")
    print(f"  公共交点: ({intersection[0]:.2f}, {intersection[1]:.2f})")
    for plane in sorted(lines_dict.keys()):
        for direction in sorted(lines_dict[plane].keys()):
            count = len(lines_dict[plane][direction])
            print(f"  平面 {plane}, 方向 '{direction}': {count} 条线")

    # 将defaultdict转为普通dict返回
    return dict(lines_dict), intersection