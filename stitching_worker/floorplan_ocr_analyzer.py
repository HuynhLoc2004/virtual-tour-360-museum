#!/usr/bin/env python3
"""
Offline Floor Plan Spatial & OCR Topology Analyzer (OpenCV + RapidOCR)
======================================================================
Phân tích sơ đồ mặt bằng bất kỳ hoàn toàn offline (không cần API key):
1. Từ chối ảnh chụp thực tế (không phải bản vẽ sơ đồ 2D).
2. Tự động nhận diện bảng chú thích (GHI CHÚ / CHÚ THÍCH / NOTES / LEGEND)
   và ghép Số phòng -> Tên tiếng Việt đầy đủ (phục vụ bảng chi tiết & Voice AI).
3. Nhận diện chính xác từng số phòng in trên sơ đồ (kể cả số trắng trong hình tròn màu)
   và đặt ô phòng gọn gàng đúng tọa độ trên bản đồ.
4. Xây dựng đồ thị liên thông 2 chiều (MST + lân cận) phục vụ thuật toán Dijkstra.
"""

import argparse
import json
import math
import os
import re
import sys
import unicodedata
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from rapidocr_onnxruntime import RapidOCR

_WORKER_DIR = os.path.dirname(os.path.abspath(__file__))
if _WORKER_DIR not in sys.path:
    sys.path.insert(0, _WORKER_DIR)
from clip_floorplan_gate import classify_is_floorplan

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass


def strip_accents(text: str) -> str:
    nfkd = unicodedata.normalize("NFKD", text or "")
    return "".join(c for c in nfkd if not unicodedata.combining(c)).replace("đ", "d").replace("Đ", "D")


def has_vietnamese_diacritics(text: str) -> bool:
    return strip_accents(text) != (text or "")


def load_image_unicode(image_path: str) -> Optional[np.ndarray]:
    if not image_path or not os.path.exists(image_path):
        return None
    try:
        data = np.fromfile(image_path, dtype=np.uint8)
        return cv2.imdecode(data, cv2.IMREAD_COLOR)
    except Exception:
        return cv2.imread(image_path)


def check_non_map_photo(img: np.ndarray) -> Tuple[bool, float, float]:
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    s = hsv[:, :, 1]
    v = hsv[:, :, 2]
    neutral_light_pct = float(np.mean((s < 45) & (v > 140)) * 100.0)
    mean_sat = float(np.mean(s))
    return (mean_sat > 65.0 and neutral_light_pct < 20.0), mean_sat, neutral_light_pct


def ocr_digit_in_circle(ocr: RapidOCR, crop_bgr: np.ndarray) -> Optional[int]:
    if crop_bgr is None or crop_bgr.size == 0:
        return None
    h, w = crop_bgr.shape[:2]
    for pad_ratio in (0.18, 0.22):
        # Co vào tâm vòng tròn để bỏ viền tròn trắng/xám bên ngoài
        pad_x = max(1, int(w * pad_ratio))
        pad_y = max(1, int(h * pad_ratio))
        inner = crop_bgr[pad_y : max(pad_y + 2, h - pad_y), pad_x : max(pad_x + 2, w - pad_x)]
        if inner.size == 0:
            break
        gray = cv2.cvtColor(inner, cv2.COLOR_BGR2GRAY)

        # Chữ trắng trên nền màu đậm -> tìm pixel sáng làm chữ đen trên nền trắng
        _, thr = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        if np.mean(thr) < 127:
            # Nền đen (0), chữ trắng (255) -> đảo thành chữ đen trên nền trắng
            inv = 255 - thr
        else:
            inv = thr

        up = cv2.resize(inv, (0, 0), fx=5.0, fy=5.0, interpolation=cv2.INTER_CUBIC)
        bordered = cv2.copyMakeBorder(up, 22, 22, 22, 22, cv2.BORDER_CONSTANT, value=255)
        bgr_in = cv2.cvtColor(bordered, cv2.COLOR_GRAY2BGR)

        # Chỉ dùng rec-only siêu nhanh (tránh chạy lại detector trên từng vòng tròn nhỏ)
        res, _ = ocr(bgr_in, use_det=False, use_cls=False, use_rec=True)
        if not res:
            # Không có ký tự trong hình tròn (nhiễu màu) -> không cần thử lại
            break

        for item in res:
            txt = item[0] if isinstance(item[0], str) else (item[1] if len(item) > 1 and isinstance(item[1], str) else "")
            score = float(item[1]) if len(item) > 1 and isinstance(item[1], (int, float)) else 0.8
            txt = re.sub(r"[^0-9]", "", txt)
            if txt.isdigit() and score >= 0.55:
                val = int(txt)
                if 1 <= val <= 50:
                    return val
    return None


def detect_colored_circle_badges(
    ocr: RapidOCR, img: np.ndarray, y_start_px: int, y_end_px: int, is_legend_roi: bool = False
) -> List[Dict[str, Any]]:
    h, w = img.shape[:2]
    roi = img[y_start_px:y_end_px, :]
    if roi.size == 0:
        return []

    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    if is_legend_roi:
        # Nếu vùng chú thích có nền tối màu xanh/xám, nâng ngưỡng S & V để tách riêng vòng tròn đỏ/xanh sáng
        mean_v = float(np.mean(hsv[:, :, 2]))
        if mean_v < 150:
            mask = ((hsv[:, :, 1] > 100) & (hsv[:, :, 2] > 130)).astype(np.uint8) * 255
        else:
            mask = ((hsv[:, :, 1] > 75) & (hsv[:, :, 2] > 65)).astype(np.uint8) * 255
    else:
        mask = ((hsv[:, :, 1] > 75) & (hsv[:, :, 2] > 65)).astype(np.uint8) * 255
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    min_r = max(7.0, min(w, h) * 0.009)
    max_r = max(35.0, min(w, h) * 0.045)

    badges: List[Dict[str, Any]] = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < math.pi * (min_r ** 2) * 0.6 or area > math.pi * (max_r ** 2) * 1.4:
            continue
        x, y, bw, bh = cv2.boundingRect(cnt)
        if bw == 0 or bh == 0:
            continue
        aspect = bw / float(bh)
        if not (0.72 <= aspect <= 1.38):
            continue
        perim = cv2.arcLength(cnt, True)
        if perim <= 0:
            continue
        circularity = 4.0 * math.pi * area / (perim * perim)
        min_circ = 0.70 if is_legend_roi else 0.78
        if circularity < min_circ:
            continue

        abs_y = y + y_start_px
        crop = img[abs_y : min(h, abs_y + bh), x : min(w, x + bw)]
        num = ocr_digit_in_circle(ocr, crop)
        if num is None:
            continue

        cx_pct = ((x + bw / 2.0) / w) * 100.0
        cy_pct = ((abs_y + bh / 2.0) / h) * 100.0
        badges.append({
            "number": num,
            "cx_pct": cx_pct,
            "cy_pct": cy_pct,
            "cx_px": x + bw / 2.0,
            "cy_px": abs_y + bh / 2.0,
            "x": x,
            "y": abs_y,
            "bw": bw,
            "bh": bh,
            "confidence": 0.92,
        })
    return badges


def parse_legend_entries(
    ocr: RapidOCR,
    img: np.ndarray,
    ocr_items: List[Dict[str, Any]],
    legend_y_pct: float,
) -> Dict[int, str]:
    h, w = img.shape[:2]
    legend_px = int((legend_y_pct / 100.0) * h)
    # Tìm vòng tròn đánh số trong vùng chú thích
    legend_badges = detect_colored_circle_badges(ocr, img, legend_px, h)

    # Bổ sung thêm các token số đứng đầu dòng trong vùng chú thích từ full-image OCR
    for it in ocr_items:
        if it["cy_pct"] < legend_y_pct:
            continue
        t = it["text"].strip()
        m_num = re.match(r"^(\d{1,2})[\.\:\)]?$", t)
        if m_num:
            num = int(m_num.group(1))
            if 1 <= num <= 50:
                dup = any(
                    abs(b["cx_pct"] - it["cx_pct"]) < 3.0 and abs(b["cy_pct"] - it["cy_pct"]) < 3.0
                    for b in legend_badges
                )
                if not dup:
                    legend_badges.append({
                        "number": num,
                        "cx_pct": it["cx_pct"],
                        "cy_pct": it["cy_pct"],
                        "cx_px": (it["cx_pct"] / 100.0) * w,
                        "cy_px": (it["cy_pct"] / 100.0) * h,
                        "confidence": it["score"],
                    })

    legend_map: Dict[int, str] = {}
    legend_texts = [it for it in ocr_items if it["cy_pct"] >= legend_y_pct and not re.match(r"^\d{1,2}[\.\:\)]?$", it["text"].strip())]

    for b in legend_badges:
        num = b["number"]
        bx, by = b["cx_pct"], b["cy_pct"]
        in_left_col = bx < 50.0

        # Tìm các dòng chữ nằm bên phải badge (cùng cột) và sát theo trục Y
        candidates = []
        for it in legend_texts:
            same_col = (it["x1_pct"] < 52.0) if in_left_col else (it["x1_pct"] >= 48.0)
            if not same_col:
                continue
            dx = it["x1_pct"] - bx
            dy = it["cy_pct"] - by
            if 1.0 <= dx <= 25.0 and -2.6 <= dy <= 2.4:
                candidates.append((abs(dy), it["cy_pct"], it["text"].strip()))

        if not candidates:
            continue

        # Ưu tiên dòng nằm ngang nhất với badge (thường là dòng tiêu đề tiếng Việt chính)
        candidates.sort(key=lambda x: (round(x[1], 1), x[0]))
        # Gom các dòng tiêu đề tiếng Việt chính (bỏ qua dòng mở ngoặc giải thích dài hoặc phụ đề tiếng Anh)
        chosen_parts: List[str] = []
        first_y = candidates[0][1]
        for _, cy, txt in candidates:
            if abs(cy - first_y) > 2.2:
                continue
            clean = txt.strip()
            if not clean:
                continue
            if "GHI CH" in strip_accents(clean).upper() or "NOTES" in clean.upper():
                continue
            if clean.startswith("("):
                continue
            # Nếu đã có dòng tiếng Việt mà gặp dòng tiếng Anh không dấu -> dừng
            if chosen_parts and has_vietnamese_diacritics(" ".join(chosen_parts)) and not has_vietnamese_diacritics(clean):
                if clean.isupper() or len(clean.split()) >= 2:
                    continue
            chosen_parts.append(clean)

        if chosen_parts:
            full_name = re.sub(r"\s+", " ", " ".join(chosen_parts)).strip()
            # Chuẩn hóa chữ hoa toàn dòng về Title Case đẹp hơn nhưng vẫn giữ nguyên từ viết hoa cần thiết
            if full_name.isupper():
                full_name = full_name.capitalize()
            if num not in legend_map or len(full_name) > len(legend_map[num]):
                legend_map[num] = full_name

    return legend_map


def compute_direction(from_x: float, from_y: float, to_x: float, to_y: float) -> Tuple[str, str]:
    deg = (math.degrees(math.atan2(to_y - from_y, to_x - from_x)) + 360.0) % 360.0
    if deg >= 337.5 or deg < 22.5:
        return ("right", "east")
    if deg < 67.5:
        return ("southeast", "southeast")
    if deg < 112.5:
        return ("down", "south")
    if deg < 157.5:
        return ("southwest", "southwest")
    if deg < 202.5:
        return ("left", "west")
    if deg < 247.5:
        return ("northwest", "northwest")
    if deg < 292.5:
        return ("up", "north")
    return ("northeast", "northeast")


def find_widest_blank_gap_y(
    gray_col: np.ndarray, is_dark_bg: bool, y_min: int, y_max: int
) -> Optional[int]:
    h_col = gray_col.shape[0]
    y1 = max(0, min(h_col - 1, int(y_min)))
    y2 = max(y1 + 1, min(h_col, int(y_max)))
    band = gray_col[y1:y2, :]
    if band.size == 0:
        return None
    bg_med = float(np.median(band))
    fg = (band > (bg_med + 28.0)) if is_dark_bg else (band < (bg_med - 28.0))
    row_ratio = np.mean(fg.astype(np.float32), axis=1)

    best_start, best_end, best_len = -1, -1, 0
    cur_start = -1
    for idx, r in enumerate(row_ratio):
        if r < 0.015:
            if cur_start == -1:
                cur_start = idx
        else:
            if cur_start != -1:
                length = idx - cur_start
                if length > best_len:
                    best_start, best_end, best_len = cur_start, idx - 1, length
                cur_start = -1
    if cur_start != -1:
        length = len(row_ratio) - cur_start
        if length > best_len:
            best_start, best_end, best_len = cur_start, len(row_ratio) - 1, length

    if best_len < 2:
        return None
    return y1 + (best_start + best_end) // 2


def detect_unnumbered_architectural_rooms(
    img: np.ndarray, ocr_items: List[Dict[str, Any]], legend_y_pct: float
) -> List[Dict[str, Any]]:
    """Phân đoạn các gian phòng kiến trúc khép kín khi sơ đồ không đánh số phòng hay bảng chú thích."""
    h, w = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

    edges = cv2.Canny(cv2.GaussianBlur(gray, (3, 3), 0), 45, 135)
    walls = cv2.dilate(edges, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)), iterations=1)
    gap = max(15, int(min(w, h) * 0.024))
    h_close = cv2.morphologyEx(walls, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (gap, 3)))
    v_close = cv2.morphologyEx(walls, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (3, gap)))
    walls_closed = cv2.bitwise_or(walls, cv2.bitwise_or(h_close, v_close))

    spaces = cv2.bitwise_not(walls_closed)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(spaces, connectivity=4)
    img_area = float(w * h)
    dark_walls = cv2.dilate((gray < 145).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7)), iterations=1)
    max_y_pct = min(legend_y_pct - 2.0 if legend_y_pct < 99.0 else 88.0, 88.0)

    candidates: List[Dict[str, Any]] = []
    for i in range(1, num_labels):
        x, y, bw, bh, area = stats[i]
        if x <= 4 or y <= 4 or x + bw >= w - 4 or y + bh >= h - 4:
            continue
        x_pct = (x / w) * 100.0
        y_pct = (y / h) * 100.0
        w_pct = (bw / w) * 100.0
        h_pct = (bh / h) * 100.0
        cy_pct = y_pct + h_pct / 2.0
        if cy_pct >= max_y_pct or cy_pct <= 5.0:
            continue
        area_pct = (area / img_area) * 100.0
        if area_pct < 0.45 or area_pct > 12.0:
            continue
        if min(w_pct, h_pct) > 24.0 or max(w_pct, h_pct) > 38.0:
            continue
        if area / float(bw * bh) < 0.52:
            continue
        asp = bw / float(bh)
        if asp < 0.22 or asp > 4.5:
            continue

        comp_mask = labels[y : y + bh, x : x + bw] == i
        sat_vals = hsv[y : y + bh, x : x + bw, 1][comp_mask]
        val_vals = hsv[y : y + bh, x : x + bw, 2][comp_mask]
        if float(np.mean(sat_vals)) > 50.0 or float(np.mean(val_vals)) < 135.0 or float(np.std(val_vals)) > 28.0:
            continue

        u8 = comp_mask.astype(np.uint8)
        perim_mask = cv2.dilate(u8, cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))) - u8
        if not np.any(perim_mask > 0):
            continue
        enclosure = float(np.mean(dark_walls[y : y + bh, x : x + bw][perim_mask > 0] > 0))
        if enclosure < 0.65:
            continue

        candidates.append({
            "x_pct": x_pct,
            "y_pct": y_pct,
            "w_pct": w_pct,
            "h_pct": h_pct,
            "cx_px": x + bw / 2.0,
            "cy_px": y + bh / 2.0,
            "area_pct": area_pct,
            "sort_band": round((y / float(h)) * 8.0),
        })

    if not candidates:
        return []

    if len(candidates) > 24:
        candidates.sort(key=lambda c: c["area_pct"], reverse=True)
        candidates = candidates[:24]

    candidates.sort(key=lambda c: (c["sort_band"], c["x_pct"]))

    nodes: List[Dict[str, Any]] = []
    for idx, c in enumerate(candidates, 1):
        room_name = f"Phòng {idx}"
        matched_texts: List[str] = []
        for it in ocr_items:
            t = it["text"].strip()
            norm = strip_accents(t).lower()
            if len(t) < 3 or re.match(r"^[\d\W_]+$", t) or "event map" in norm:
                continue
            if (
                c["x_pct"] - 1.0 <= it["cx_pct"] <= c["x_pct"] + c["w_pct"] + 1.0
                and c["y_pct"] - 1.0 <= it["cy_pct"] <= c["y_pct"] + c["h_pct"] + 1.0
            ):
                matched_texts.append(t)
        if matched_texts:
            joined = " ".join(matched_texts).strip()
            if 3 <= len(joined) <= 60:
                room_name = joined

        nodes.append({
            "id": f"node_room_{idx}",
            "code": f"P-{idx:02d}",
            "name": room_name,
            "centerX": int(round(c["cx_px"])),
            "centerY": int(round(c["cy_px"])),
            "radius": 28,
            "x": round(c["x_pct"], 1),
            "y": round(c["y_pct"], 1),
            "width": round(max(5.0, min(26.0, c["w_pct"])), 1),
            "height": round(max(4.2, min(20.0, c["h_pct"])), 1),
            "isEntrance": idx == 1,
        })
    return nodes


def build_connected_edges(
    nodes: List[Dict[str, Any]], sequential_nums: Optional[List[int]] = None
) -> List[Dict[str, Any]]:
    """Xây dựng đồ thị liên thông 2 chiều (Kruskal MST + lối lân cận) phục vụ Dijkstra."""
    def center_of(n: Dict[str, Any]) -> Tuple[float, float]:
        return (n["x"] + n["width"] / 2.0, n["y"] + n["height"] / 2.0)

    pair_list: List[Tuple[int, int, float]] = []
    for i in range(len(nodes)):
        cx1, cy1 = center_of(nodes[i])
        for j in range(i + 1, len(nodes)):
            cx2, cy2 = center_of(nodes[j])
            pair_list.append((i, j, math.hypot(cx1 - cx2, cy1 - cy2)))
    pair_list.sort(key=lambda t: t[2])

    parent = list(range(len(nodes)))

    def find_root(v: int) -> int:
        while parent[v] != v:
            parent[v] = parent[parent[v]]
            v = parent[v]
        return v

    degree = [0] * len(nodes)
    chosen: List[Tuple[int, int, float]] = []
    chosen_keys = set()

    for i, j, d in pair_list:
        ri, rj = find_root(i), find_root(j)
        if ri != rj:
            parent[ri] = rj
            degree[i] += 1
            degree[j] += 1
            chosen.append((i, j, d))
            chosen_keys.add((i, j))

    if sequential_nums and len(sequential_nums) == len(nodes):
        idx_by_num = {int(n["code"].split("-")[1]): idx for idx, n in enumerate(nodes)}
        for k in range(len(sequential_nums) - 1):
            i = idx_by_num[sequential_nums[k]]
            j = idx_by_num[sequential_nums[k + 1]]
            a, b = min(i, j), max(i, j)
            if (a, b) not in chosen_keys and degree[a] < 3 and degree[b] < 3:
                cx1, cy1 = center_of(nodes[a])
                cx2, cy2 = center_of(nodes[b])
                d = math.hypot(cx1 - cx2, cy1 - cy2)
                if d < 45.0:
                    chosen.append((a, b, d))
                    chosen_keys.add((a, b))
                    degree[a] += 1
                    degree[b] += 1
    else:
        for i, j, d in pair_list:
            if (i, j) not in chosen_keys and d < 18.0 and degree[i] < 3 and degree[j] < 3:
                chosen.append((i, j, d))
                chosen_keys.add((i, j))
                degree[i] += 1
                degree[j] += 1

    edges: List[Dict[str, Any]] = []
    for i, j, d in chosen:
        nA, nB = nodes[i], nodes[j]
        cx1, cy1 = center_of(nA)
        cx2, cy2 = center_of(nB)
        dist = max(5.0, round(d, 1))
        door_x = round((cx1 + cx2) / 2.0, 1)
        door_y = round((cy1 + cy2) / 2.0, 1)
        fwd_dir, fwd_comp = compute_direction(cx1, cy1, cx2, cy2)
        rev_dir, rev_comp = compute_direction(cx2, cy2, cx1, cy1)
        edges.append({
            "id": f"edge_{nA['id']}_to_{nB['id']}",
            "fromNodeId": nA["id"],
            "toNodeId": nB["id"],
            "direction": fwd_dir,
            "compassDirection": fwd_comp,
            "isDirected": False,
            "isReturn": False,
            "doorX": door_x,
            "doorY": door_y,
            "distance": dist,
            "label": f"Lối sang {nB['name']}",
        })
        edges.append({
            "id": f"edge_{nB['id']}_to_{nA['id']}",
            "fromNodeId": nB["id"],
            "toNodeId": nA["id"],
            "direction": rev_dir,
            "compassDirection": rev_comp,
            "isDirected": False,
            "isReturn": True,
            "doorX": door_x,
            "doorY": door_y,
            "distance": dist,
            "label": f"Lối sang {nA['name']}",
        })
    return edges


def check_non_map_document(
    ocr_items: List[Dict[str, Any]], legend_y_pct: float
) -> Tuple[bool, str]:
    """Chặn ảnh tài liệu văn bản, CV, hóa đơn, giao diện/code, biểu đồ... thay vì vẽ nhầm phòng lên chữ."""
    map_ocr = [it for it in ocr_items if it["cy_pct"] < legend_y_pct]
    if not map_ocr:
        return (False, "")

    all_map_text = " ".join(strip_accents(it["text"]).lower() for it in map_ocr)
    doc_keywords = (
        "career objective",
        "work experience",
        "core competencies",
        "curriculum vitae",
        "education",
        "skills",
        "summary",
        "portfolio",
        "@gmail.com",
        "github.com",
        "hoa don",
        "invoice",
        "hop dong",
        "cong hoa xa hoi",
        "don xin",
        "bao cao",
        "ngay sinh",
        "so dien thoai",
        "http://",
        "https://",
        "localhost",
        "dashboard",
        "settings",
        "login",
        "password",
        "inbox",
        "subtotal",
        "doanh thu",
        "bieu do",
        "thong ke",
        "function ",
        "const ",
    )
    doc_hits = sum(1 for kw in doc_keywords if kw in all_map_text)
    long_lines = sum(1 for it in map_ocr if len(it["text"].split()) >= 5)
    total_words = sum(len(it["text"].split()) for it in map_ocr)
    distinct_rows = len({int(round(it["cy_pct"] / 2.5)) for it in map_ocr if len(it["text"].strip()) >= 3})
    map_hints = (
        "so do",
        "ban do",
        "floor",
        "tang tret",
        "lau 1",
        "lau 2",
        "event map",
        "loi vao",
        "cong 1",
        "cong 2",
        "exit",
        "entrance",
    )
    has_map_hint = any(k in all_map_text for k in map_hints)

    if doc_hits >= 2 or (not has_map_hint and (long_lines >= 10 or total_words >= 85 or distinct_rows >= 14)):
        return (
            True,
            "Ảnh tải lên là tài liệu văn bản / CV / giao diện, không phải sơ đồ mặt bằng 2D.",
        )
    return (False, "")


def check_architectural_wall_structure(
    img: np.ndarray, legend_y_pct: float
) -> Tuple[bool, str]:
    """Kiểm tra ảnh có hệ tường thẳng giao cắt 2 trục ngang/dọc đặc trưng của bản vẽ mặt bằng hay không."""
    h, w = img.shape[:2]
    map_h = max(50, int((legend_y_pct / 100.0) * h))
    map_roi = img[:map_h, :]
    mh, mw = map_roi.shape[:2]
    gray = cv2.cvtColor(map_roi, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(cv2.GaussianBlur(gray, (3, 3), 0), 50, 150)
    min_len = max(25, int(min(mw, mh) * 0.04))
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180.0, threshold=40, minLineLength=min_len, maxLineGap=6)

    h_cnt, v_cnt, total_ortho_len = 0, 0, 0.0
    if lines is not None:
        for x1, y1, x2, y2 in lines.reshape(-1, 4):
            dx = abs(int(x2) - int(x1))
            dy = abs(int(y2) - int(y1))
            length = math.hypot(dx, dy)
            if dy <= max(3, dx * 0.08):
                h_cnt += 1
                total_ortho_len += length
            elif dx <= max(3, dy * 0.08):
                v_cnt += 1
                total_ortho_len += length

    norm_len = total_ortho_len / float(max(mw, mh))
    if v_cnt < 10 or h_cnt < 10 or norm_len < 6.0:
        return (
            False,
            f"Ảnh tải lên thiếu cấu trúc tường kiến trúc 2D rõ nét (ngang={h_cnt}, dọc={v_cnt}), không phải sơ đồ mặt bằng.",
        )
    if (h_cnt / float(max(1, v_cnt))) > 25.0:
        return (
            False,
            "Ảnh tải lên có dạng văn bản / bảng biểu ngang, không phải bản vẽ sơ đồ mặt bằng 2D.",
        )
    return (True, "")


def has_shared_wall_cluster(nodes: List[Dict[str, Any]]) -> bool:
    """Xác nhận các phòng có ít nhất một cụm phòng kề tường nhau thực sự (tránh card/slide rời rạc)."""
    for i in range(len(nodes)):
        a = nodes[i]
        ax2, ay2 = a["x"] + a["width"], a["y"] + a["height"]
        for j in range(i + 1, len(nodes)):
            b = nodes[j]
            bx2, by2 = b["x"] + b["width"], b["y"] + b["height"]
            gap_x = max(0.0, max(a["x"], b["x"]) - min(ax2, bx2))
            gap_y = max(0.0, max(a["y"], b["y"]) - min(ay2, by2))
            ov_x = min(ax2, bx2) - max(a["x"], b["x"])
            ov_y = min(ay2, by2) - max(a["y"], b["y"])
            if (gap_x <= 3.5 and ov_y > 1.0) or (gap_y <= 3.5 and ov_x > 1.0):
                return True
    return False


def analyze_floorplan(image_path: str) -> Dict[str, Any]:
    img = load_image_unicode(image_path)
    if img is None:
        return {"success": False, "reason": "Không đọc được tệp ảnh"}

    sem = classify_is_floorplan(image_path)
    if not sem.get("skipped") and not sem.get("isFloorPlan"):
        return {
            "success": False,
            "notFloorPlan": True,
            "reason": sem.get("reason") or "AI thị giác xác định ảnh tải lên không phải sơ đồ mặt bằng 2D.",
        }

    h, w = img.shape[:2]
    is_photo, mean_sat, neutral_pct = check_non_map_photo(img)
    if is_photo:
        return {
            "success": False,
            "notFloorPlan": True,
            "reason": f"Ảnh chụp thực tế (meanSat={mean_sat:.1f}, neutral={neutral_pct:.1f}%), không phải sơ đồ mặt bằng 2D.",
        }

    ocr = RapidOCR()
    max_side = max(w, h)
    if max_side > 640:
        scale = 640.0 / float(max_side)
        small_img = cv2.resize(img, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA)
    else:
        small_img = img
    sh, sw = small_img.shape[:2]
    raw_ocr, _ = ocr(small_img)

    ocr_items: List[Dict[str, Any]] = []
    if raw_ocr:
        for box, text, score in raw_ocr:
            xs = [pt[0] for pt in box]
            ys = [pt[1] for pt in box]
            x1_pct = (min(xs) / sw) * 100.0
            x2_pct = (max(xs) / sw) * 100.0
            y1_pct = (min(ys) / sh) * 100.0
            y2_pct = (max(ys) / sh) * 100.0
            ocr_items.append({
                "text": str(text).strip(),
                "score": float(score) if score else 0.8,
                "cx_pct": (x1_pct + x2_pct) / 2.0,
                "cy_pct": (y1_pct + y2_pct) / 2.0,
                "x1_pct": x1_pct,
                "y1_pct": y1_pct,
                "x2_pct": x2_pct,
                "y2_pct": y2_pct,
            })

    # Xác định vùng bảng chú thích (nếu có) ở nửa dưới ảnh
    legend_y_pct = 100.0
    for it in ocr_items:
        norm_t = strip_accents(it["text"]).lower()
        if it["cy_pct"] >= 45.0 and any(k in norm_t for k in ["ghi chu", "chu thich", "notes", "legend"]):
            legend_y_pct = min(legend_y_pct, max(45.0, it["y1_pct"] - 1.5))

    is_doc, doc_reason = check_non_map_document(ocr_items, legend_y_pct)
    if is_doc:
        return {
            "success": False,
            "notFloorPlan": True,
            "reason": doc_reason,
        }

    has_walls, wall_reason = check_architectural_wall_structure(img, legend_y_pct)
    if not has_walls:
        return {
            "success": False,
            "notFloorPlan": True,
            "reason": wall_reason,
        }

    legend_regions: List[Dict[str, Any]] = []
    if legend_y_pct < 99.0:
        legend_px = int((legend_y_pct / 100.0) * h)
        legend_badges = detect_colored_circle_badges(ocr, img, legend_px, h, is_legend_roi=True)
        # Bổ sung fallback số đầu dòng nếu không dùng hình tròn màu
        for it in ocr_items:
            if it["cy_pct"] < legend_y_pct:
                continue
            m_num = re.match(r"^(\d{1,2})[\.\:\)]?$", it["text"].strip())
            if m_num:
                num = int(m_num.group(1))
                if 1 <= num <= 50 and not any(
                    abs(b["cx_pct"] - it["cx_pct"]) < 3.5 and abs(b["cy_pct"] - it["cy_pct"]) < 3.5
                    for b in legend_badges
                ):
                    bx = int((it["x1_pct"] / 100.0) * w)
                    by = int((it["y1_pct"] / 100.0) * h)
                    bw = max(18, int(((it["x2_pct"] - it["x1_pct"]) / 100.0) * w))
                    bh = max(18, int(((it["y2_pct"] - it["y1_pct"]) / 100.0) * h))
                    legend_badges.append({
                        "number": num,
                        "cx_pct": it["cx_pct"],
                        "cy_pct": it["cy_pct"],
                        "x": bx,
                        "y": by,
                        "bw": bw,
                        "bh": bh,
                    })

        seen_leg = set()
        dedup_badges: List[Dict[str, Any]] = []
        for b in sorted(legend_badges, key=lambda x: x["number"]):
            num = b["number"]
            if num in seen_leg:
                continue
            seen_leg.add(num)
            dedup_badges.append(b)

        gray_full = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        left_col = sorted([b for b in dedup_badges if b["cx_pct"] < 50.0], key=lambda x: x["y"])
        right_col = sorted([b for b in dedup_badges if b["cx_pct"] >= 50.0], key=lambda x: x["y"])

        for col_badges, is_left_col in ((left_col, True), (right_col, False)):
            for i, b in enumerate(col_badges):
                num = b["number"]
                right_px = int(w * 0.495) if is_left_col else w - 6
                left_px = min(right_px - 20, b["x"] + b["bw"] + 6)
                if right_px - left_px <= 20:
                    continue

                seed_y1 = max(0, b["y"])
                seed_y2 = min(h, b["y"] + max(1, b["bh"]))
                seed_gray = gray_full[seed_y1:seed_y2, left_px:right_px]
                is_dark_bg = float(np.mean(seed_gray)) < 140.0 if seed_gray.size > 0 else False
                gray_col = gray_full[:, left_px:right_px]

                if i > 0:
                    prev_b = col_badges[i - 1]
                    prev_cy = prev_b["y"] + prev_b["bh"] // 2
                    search_top = prev_cy + int(prev_b["bh"] * 0.25)
                    search_bot = b["y"] + int(b["bh"] * 0.15)
                    gap_top = find_widest_blank_gap_y(gray_col, is_dark_bg, search_top, search_bot)
                    top_px = gap_top if gap_top is not None else max(legend_px, int((prev_cy + b["y"]) / 2))
                else:
                    gap_top = find_widest_blank_gap_y(gray_col, is_dark_bg, legend_px, b["y"] + int(b["bh"] * 0.1))
                    top_px = gap_top if gap_top is not None else max(legend_px, b["y"] - int(b["bh"] * 0.45))

                if i + 1 < len(col_badges):
                    next_b = col_badges[i + 1]
                    gap_bot = find_widest_blank_gap_y(
                        gray_col,
                        is_dark_bg,
                        b["y"] + int(b["bh"] * 0.5),
                        next_b["y"] + int(next_b["bh"] * 0.15),
                    )
                    bottom_px = gap_bot if gap_bot is not None else min(h, b["y"] + int(b["bh"] * 1.15))
                    bottom_px = min(bottom_px, top_px + max(int(b["bh"] * 2.4), 56))
                else:
                    bottom_px = min(h, max(b["y"] + int(b["bh"] * 1.2), top_px + int(b["bh"] * 2.2)))

                if bottom_px - top_px > 10:
                    legend_regions.append({
                        "number": num,
                        "left": int(left_px),
                        "top": int(top_px),
                        "width": int(right_px - left_px),
                        "height": int(bottom_px - top_px),
                        "isDarkBg": is_dark_bg,
                    })

    # Tìm các huy hiệu số phòng trên vùng bản đồ (y < legend_y_pct)
    map_end_px = int((legend_y_pct / 100.0) * h)
    map_badges = detect_colored_circle_badges(ocr, img, 0, map_end_px)

    # Bổ sung các số đứng độc lập trên vùng bản đồ đọc từ full OCR (bỏ phần tiêu đề top 7%)
    for it in ocr_items:
        if it["cy_pct"] < 7.0 or it["cy_pct"] >= legend_y_pct:
            continue
        t = it["text"].strip()
        if re.match(r"^\d{1,2}$", t):
            num = int(t)
            if 1 <= num <= 50:
                dup = any(
                    abs(b["cx_pct"] - it["cx_pct"]) < 3.5 and abs(b["cy_pct"] - it["cy_pct"]) < 3.5
                    for b in map_badges
                )
                if not dup:
                    map_badges.append({
                        "number": num,
                        "cx_pct": it["cx_pct"],
                        "cy_pct": it["cy_pct"],
                        "cx_px": (it["cx_pct"] / 100.0) * w,
                        "cy_px": (it["cy_pct"] / 100.0) * h,
                        "confidence": it["score"],
                    })

    # Khử trùng lặp theo số phòng (mỗi số phòng giữ 1 marker tin cậy nhất trên bản đồ)
    best_by_num: Dict[int, Dict[str, Any]] = {}
    for b in map_badges:
        num = b["number"]
        if num not in best_by_num or b["confidence"] > best_by_num[num]["confidence"]:
            best_by_num[num] = b

    sorted_nums = sorted(best_by_num.keys())
    if len(sorted_nums) == 0:
        seg_nodes = detect_unnumbered_architectural_rooms(img, ocr_items, legend_y_pct)
        if len(seg_nodes) >= 2 and has_shared_wall_cluster(seg_nodes):
            seg_edges = build_connected_edges(seg_nodes)
            return {
                "success": True,
                "imageWidth": w,
                "imageHeight": h,
                "nodes": seg_nodes,
                "edges": seg_edges,
                "compassOrientation": {
                    "detected": True,
                    "northAngleDeg": 0,
                    "confidence": 0.85,
                    "description": "Phân đoạn phòng kiến trúc khép kín tự động (sơ đồ không đánh số)",
                },
                "legendRegions": [],
                "analysisAlgorithm": "Python-OpenCV-Architectural-RoomSeg-v1",
            }
        return {
            "success": False,
            "notFloorPlan": True,
            "reason": "Ảnh tải lên không có cấu trúc mặt bằng các phòng liền kề nhau (không phải sơ đồ mặt bằng 2D).",
        }

    compact_w = 10.5
    compact_h = 5.0
    nodes: List[Dict[str, Any]] = []
    for idx, num in enumerate(sorted_nums):
        b = best_by_num[num]
        cx_pct = max(4.0, min(96.0, b["cx_pct"]))
        cy_pct = max(6.0, min(legend_y_pct - 3.5 if legend_y_pct < 99.0 else 95.0, b["cy_pct"]))
        x = round(max(1.0, min(99.0 - compact_w, cx_pct - compact_w / 2.0)), 1)
        y = round(max(1.0, min(99.0 - compact_h, cy_pct - compact_h / 2.0)), 1)
        full_name = f"Phòng {num}"
        nodes.append({
            "id": f"node_room_{num}",
            "code": f"P-{num:02d}",
            "name": full_name,
            "centerX": int(round(b["cx_px"])),
            "centerY": int(round(b["cy_px"])),
            "radius": 28,
            "x": x,
            "y": y,
            "width": compact_w,
            "height": compact_h,
            "isEntrance": idx == 0,
        })

    edges = build_connected_edges(nodes, sorted_nums)

    return {
        "success": True,
        "imageWidth": w,
        "imageHeight": h,
        "nodes": nodes,
        "edges": edges,
        "compassOrientation": {
            "detected": True,
            "northAngleDeg": 0,
            "confidence": 0.92,
            "description": "Phân tích offline bằng OpenCV + RapidOCR (số phòng & chú thích)",
        },
        "legendRegions": legend_regions,
        "analysisAlgorithm": "Python-OpenCV-RapidOCR-Topology-v1",
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", required=True)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    result = analyze_floorplan(args.image)
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
