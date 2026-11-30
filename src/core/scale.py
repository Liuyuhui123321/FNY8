"""尺度恢复（mm/像素）：ArUco 参考物自动标定 + 手动参考物 + 单目深度尺度传递。

商业级改进点（相对 2.0 手输像素宽度）：
  1. ArUco 标记自动检测：打印一张已知边长的标记放在果旁，自动解算 mm/px 与位姿，
     无需人工量像素，消除人为读数误差。
  2. 位姿估计：solvePnP 给出标记距离与倾角，倾角过大时提示重拍（透视畸变风险）。
  3. 深度尺度传递：果与标记不在同一平面时，用单目相对深度把标记平面尺度传递到果平面，
     scale_fruit = scale_marker × (disp_marker / disp_fruit)（disp 为相对视差，越大越近）。

无参考物时返回 None，由重量引擎回退到 relative/prior 模式。
"""
import math
from typing import Dict, Optional, Tuple

import numpy as np


def detect_aruco(img_bgr: np.ndarray, marker_side_mm: float = 60.0,
                 dict_id: int = 0) -> Optional[Dict]:
    """检测 DICT_4X4_50 标记，返回 mm/px、位姿、倾角。未检测到返回 None。

    dict_id: 0 对应 cv2.aruco.DICT_4X4_50。
    """
    import cv2

    if not hasattr(cv2, 'aruco'):
        return None
    dictionary = cv2.aruco.getPredefinedDictionary(dict_id)
    params = cv2.aruco.DetectorParameters()
    detector = cv2.aruco.ArucoDetector(dictionary, params)
    corners, ids, _ = detector.detectMarkers(img_bgr)
    if ids is None or len(corners) == 0:
        return None
    # 取面积最大的标记（最靠近相机/最清晰）
    areas = [cv2.contourArea(c.reshape(-1, 2).astype(np.float32)) for c in corners]
    k = int(np.argmax(areas))
    c = corners[k].reshape(-1, 2).astype(np.float64)  # 4x2
    edges = [np.linalg.norm(c[(i + 1) % 4] - c[i]) for i in range(4)]
    side_px = float(np.mean(edges))
    if side_px < 8:
        return None
    mm_per_px = marker_side_mm / side_px

    h, w = img_bgr.shape[:2]
    f = float(max(w, h))  # 近似焦距（无标定板时的合理假设）
    K = np.array([[f, 0, w / 2.0], [0, f, h / 2.0], [0, 0, 1]], dtype=np.float64)
    half = marker_side_mm / 2.0
    obj = np.array([[-half, half, 0], [half, half, 0], [half, -half, 0], [-half, -half, 0]],
                   dtype=np.float64)
    ok, rvec, tvec = cv2.solvePnP(obj, c, K, None, flags=cv2.SOLVEPNP_IPPE_SQUARE)
    distance_mm, tilt_deg = None, None
    if ok:
        distance_mm = float(np.asarray(tvec).ravel()[2])
        R, _ = cv2.Rodrigues(rvec)
        normal = R[:, 2]
        cos_t = abs(float(normal[2])) / max(np.linalg.norm(normal), 1e-9)
        tilt_deg = math.degrees(math.acos(min(max(cos_t, 0.0), 1.0)))
    center = c.mean(axis=0)
    return {
        'found': True,
        'marker_id': int(ids[k][0]),
        'mm_per_px': mm_per_px,
        'marker_side_px': side_px,
        'marker_side_mm': marker_side_mm,
        'center': [float(center[0]), float(center[1])],
        'corners': c.tolist(),
        'distance_mm': distance_mm,
        'tilt_deg': tilt_deg,
        'bbox': [float(c[:, 0].min()), float(c[:, 1].min()),
                 float(c[:, 0].max()), float(c[:, 1].max())],
        'source': 'aruco',
    }


def manual_scale(ref_width_mm: float, ref_pixel_width: float) -> Dict:
    """2.0 兼容：手动参考物宽度换算。"""
    if ref_pixel_width <= 0:
        raise ValueError('参考物像素宽度必须大于 0')
    return {'found': True, 'mm_per_px': ref_width_mm / ref_pixel_width,
            'source': 'manual', 'tilt_deg': None, 'distance_mm': None}


def depth_corrected_scale(base_mm_per_px: float, disp_map: np.ndarray,
                          marker_bbox, fruit_bbox,
                          clamp: Tuple[float, float] = (0.5, 2.0)) -> Dict:
    """用相对视差图把标记平面尺度传递到果平面。

    disp 越大越近（Depth Anything 输出为相对逆深度）。
    scale_fruit = scale_marker × disp_marker / disp_fruit。
    """
    def region_median(bbox):
        x1, y1, x2, y2 = [int(v) for v in bbox]
        h, w = disp_map.shape[:2]
        x1, x2 = max(0, x1), min(w, x2)
        y1, y2 = max(0, y1), min(h, y2)
        if x2 <= x1 or y2 <= y1:
            return None
        return float(np.median(disp_map[y1:y2, x1:x2]))

    dm = region_median(marker_bbox)
    df = region_median(fruit_bbox)
    if dm is None or df is None or df <= 1e-6:
        return {'mm_per_px': base_mm_per_px, 'depth_ratio': 1.0, 'source': 'aruco+depth_fallback'}
    ratio = dm / df
    ratio = min(max(ratio, clamp[0]), clamp[1])
    return {'mm_per_px': base_mm_per_px * ratio, 'depth_ratio': ratio,
            'source': 'aruco+depth'}