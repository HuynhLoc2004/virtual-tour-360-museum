#!/usr/bin/env python3
"""
Trích xuất dấu vân tay thị giác đa tầng cho ảnh cổ vật (4.0 Visual Deduplication):
1. SHA-256: Phát hiện trùng lặp tệp ảnh tuyệt đối (exact match).
2. Rembg u2netp Isolation: Tách phông nền tủ kính bảo tàng & cắt sát khung cổ vật.
3. Perceptual dHash & DCT pHash (64-bit): Chống trùng khi đổi tên, nén lại, resize hoặc chỉnh sáng nhẹ.
4. HSV Color Histogram (48 chiều): Phân biệt màu men & chất liệu đặc trưng trên vùng cổ vật.
5. CLIP ViT-B/32 Vision Embedding (512 chiều, ONNX CPU): Nhận diện ngữ nghĩa cấu trúc cổ vật.
"""

import argparse
import hashlib
import json
import os
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image, ImageOps

_WORKER_DIR = os.path.dirname(os.path.abspath(__file__))
if _WORKER_DIR not in sys.path:
    sys.path.insert(0, _WORKER_DIR)

from clip_floorplan_gate import (  # noqa: E402
    CLIP_MEAN,
    CLIP_STD,
    _get_vision_session,
    _pick_embed_output,
)

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

_rembg_session: Optional[Any] = None


def _log(msg: str) -> None:
    print(f"[VisualFingerprint] {msg}", file=sys.stderr, flush=True)


def _get_rembg_session():
    global _rembg_session
    if _rembg_session is None:
        import rembg

        _rembg_session = rembg.new_session("u2netp")
    return _rembg_session


def compute_file_sha256(file_path: str) -> str:
    h = hashlib.sha256()
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _extract_isolated_subject(file_path: str) -> Tuple[Image.Image, Optional[np.ndarray], bool]:
    """
    Tách nền tủ kính bằng Rembg u2netp (hoặc tận dụng kênh alpha sẵn có),
    cắt sát vùng cổ vật (tight crop) và đặt lên nền trắng sạch.
    """
    with Image.open(file_path) as raw_im:
        fixed = ImageOps.exif_transpose(raw_im)
        has_real_alpha = False
        alpha_np: Optional[np.ndarray] = None

        if fixed.mode in ("RGBA", "LA") or (fixed.mode == "P" and "transparency" in fixed.info):
            rgba = fixed.convert("RGBA")
            a_chan = np.asarray(rgba.split()[-1])
            transparent_ratio = float(np.mean(a_chan < 20))
            opaque_ratio = float(np.mean(a_chan > 200))
            if transparent_ratio > 0.08 and opaque_ratio > 0.02:
                has_real_alpha = True
                alpha_np = a_chan
                rgb_im = rgba.convert("RGB")
            else:
                rgb_im = rgba.convert("RGB")
        else:
            rgb_im = fixed.convert("RGB")

    # Thu nhỏ ảnh quá lớn trước khi tách nền để tốc độ luôn < 1 giây/ảnh trên CPU
    max_side = 640
    if max(rgb_im.size) > max_side:
        rgb_small = rgb_im.copy()
        rgb_small.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
        if has_real_alpha and alpha_np is not None:
            alpha_pil = Image.fromarray(alpha_np).resize(rgb_small.size, Image.Resampling.BILINEAR)
            alpha_np = np.asarray(alpha_pil)
        rgb_im = rgb_small

    if not has_real_alpha:
        try:
            import rembg

            sess = _get_rembg_session()
            cut_rgba = rembg.remove(rgb_im, session=sess).convert("RGBA")
            a_chan = np.asarray(cut_rgba.split()[-1])
            fg_ratio = float(np.mean(a_chan > 80))
            if 0.02 <= fg_ratio <= 0.96:
                alpha_np = a_chan
                rgb_im = cut_rgba.convert("RGB")
                has_real_alpha = True
        except Exception as exc:
            _log(f"Rembg fallback to full frame ({exc})")

    if has_real_alpha and alpha_np is not None:
        ys, xs = np.where(alpha_np > 64)
        if len(xs) > 16 and len(ys) > 16:
            w, h = rgb_im.size
            x1, x2 = int(xs.min()), int(xs.max()) + 1
            y1, y2 = int(ys.min()), int(ys.max()) + 1
            pad_x = max(2, int((x2 - x1) * 0.04))
            pad_y = max(2, int((y2 - y1) * 0.04))
            cx1, cy1 = max(0, x1 - pad_x), max(0, y1 - pad_y)
            cx2, cy2 = min(w, x2 + pad_x), min(h, y2 + pad_y)

            cropped_rgb = rgb_im.crop((cx1, cy1, cx2, cy2))
            cropped_alpha = alpha_np[cy1:cy2, cx1:cx2]

            # Composite lên nền trắng để CLIP và Hash chỉ tập trung vào hình thái cổ vật
            rgb_arr = np.asarray(cropped_rgb, dtype=np.float32)
            a_norm = (cropped_alpha.astype(np.float32) / 255.0)[..., None]
            clean_arr = np.clip(rgb_arr * a_norm + 255.0 * (1.0 - a_norm), 0, 255).astype(np.uint8)
            return Image.fromarray(clean_arr), (cropped_alpha > 64).astype(np.uint8) * 255, True

    return rgb_im, None, False


def _bits_to_hex(bits: np.ndarray) -> str:
    val = 0
    for b in bits.flatten():
        val = (val << 1) | int(bool(b))
    return f"{val:016x}"


def compute_dhash_hex(pil_rgb: Image.Image) -> str:
    gray = cv2.cvtColor(np.asarray(pil_rgb), cv2.COLOR_RGB2GRAY)
    small = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA)
    diff = small[:, 1:] > small[:, :-1]
    return _bits_to_hex(diff)


def compute_phash_hex(pil_rgb: Image.Image) -> str:
    gray = cv2.cvtColor(np.asarray(pil_rgb), cv2.COLOR_RGB2GRAY)
    small = cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    dct = cv2.dct(small)
    low_freq = dct[:8, :8]
    # Bỏ thành phần DC [0,0] khi tính trung vị để ổn định hơn trước thay đổi độ sáng toàn ảnh
    flat_ac = np.delete(low_freq.flatten(), 0)
    med = float(np.median(flat_ac))
    bits = low_freq > med
    return _bits_to_hex(bits)


def compute_hsv_histogram(pil_rgb: Image.Image, fg_mask: Optional[np.ndarray]) -> List[float]:
    rgb = np.asarray(pil_rgb)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    mask = fg_mask if (fg_mask is not None and np.any(fg_mask > 0)) else None

    h_hist = cv2.calcHist([hsv], [0], mask, [16], [0, 180]).flatten()
    s_hist = cv2.calcHist([hsv], [1], mask, [16], [0, 256]).flatten()
    v_hist = cv2.calcHist([hsv], [2], mask, [16], [0, 256]).flatten()

    vec = np.concatenate([h_hist, s_hist, v_hist]).astype(np.float32)
    norm = float(np.linalg.norm(vec))
    if norm > 1e-12:
        vec = vec / norm
    return [round(float(x), 5) for x in vec]


def compute_clip_embedding(pil_rgb: Image.Image) -> List[float]:
    # Giữ nguyên trọn vẹn hình dáng cổ vật trong khung vuông 224x224 (padding nền trắng thay vì cắt mất góc)
    padded = ImageOps.pad(pil_rgb, (224, 224), method=Image.Resampling.BICUBIC, color=(255, 255, 255))
    arr = np.asarray(padded, dtype=np.float32) / 255.0
    chw = np.transpose(arr, (2, 0, 1))
    normed = np.expand_dims((chw - CLIP_MEAN) / CLIP_STD, axis=0).astype(np.float32)

    vis_sess = _get_vision_session()
    in_name = vis_sess.get_inputs()[0].name
    out_names = [o.name for o in vis_sess.get_outputs()]
    outputs = vis_sess.run(None, {in_name: normed})
    embed = _pick_embed_output(outputs, out_names, "image_embeds")
    norm = float(np.linalg.norm(embed))
    if norm > 1e-12:
        embed = embed / norm
    vec = embed.reshape(-1)
    return [round(float(x), 6) for x in vec]


def extract_fingerprint(file_path: str, include_probe_variants: bool = False) -> Dict[str, Any]:
    t0 = time.time()
    if not file_path or not os.path.exists(file_path):
        raise FileNotFoundError(f"Không tìm thấy tệp ảnh: {file_path}")

    sha256 = compute_file_sha256(file_path)
    subject_rgb, fg_mask, isolated = _extract_isolated_subject(file_path)
    dhash = compute_dhash_hex(subject_rgb)
    phash = compute_phash_hex(subject_rgb)
    hsv_hist = compute_hsv_histogram(subject_rgb, fg_mask)
    clip_embedding = compute_clip_embedding(subject_rgb)

    result: Dict[str, Any] = {
        "success": True,
        "sha256": sha256,
        "dhash": dhash,
        "phash": phash,
        "hsvHist": hsv_hist,
        "clipEmbedding": clip_embedding,
        "embeddingDim": len(clip_embedding),
        "isolatedForeground": isolated,
        "timingMs": int(round((time.time() - t0) * 1000)),
    }

    # Sinh thêm biến thể lật ngang & xoay 90/180/270 độ khi kiểm tra ảnh mới để chống lách bằng xoay/lật ảnh
    if include_probe_variants:
        variants: List[Dict[str, Any]] = []
        mirrored = ImageOps.mirror(subject_rgb)
        variants.append({
            "transform": "mirror",
            "dhash": compute_dhash_hex(mirrored),
            "phash": compute_phash_hex(mirrored),
            "clipEmbedding": compute_clip_embedding(mirrored),
        })
        for deg, rot_img in (
            ("rot90", subject_rgb.rotate(90, expand=True)),
            ("rot180", subject_rgb.rotate(180, expand=True)),
            ("rot270", subject_rgb.rotate(270, expand=True)),
        ):
            variants.append({
                "transform": deg,
                "dhash": compute_dhash_hex(rot_img),
                "phash": compute_phash_hex(rot_img),
                "clipEmbedding": compute_clip_embedding(rot_img),
            })
        result["variantProbes"] = variants
        result["timingMs"] = int(round((time.time() - t0) * 1000))

    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Artifact 4.0 AI Visual Fingerprint Extractor")
    parser.add_argument("--image", type=str, help="Đường dẫn tệp ảnh đơn lẻ cần trích xuất")
    parser.add_argument("--probe", action="store_true", help="Sinh thêm biến thể lật/xoay để kiểm tra trùng ảnh")
    parser.add_argument("--batch", type=str, help="Đường dẫn tệp JSON chứa mảng {id, path} cần xử lý hàng loạt")
    parser.add_argument("--serve", action="store_true", help="Chạy chế độ daemon đọc từng dòng JSON qua stdin/stdout")
    args = parser.parse_args()

    if args.serve:
        # Khởi tạo sẵn model vào RAM để phản hồi nhanh các yêu cầu liên tiếp
        try:
            _get_vision_session()
            _get_rembg_session()
        except Exception as exc:
            _log(f"Warmup warning: {exc}")
        print(json.dumps({"ready": True}), flush=True)

        for raw_line in sys.stdin:
            line = raw_line.strip()
            if not line:
                continue
            try:
                req = json.loads(line)
                req_id = req.get("reqId")
                img_path = str(req.get("path", ""))
                probe_mode = bool(req.get("probe", False))
                if not img_path:
                    raise ValueError("Missing path")
                res = extract_fingerprint(img_path, include_probe_variants=probe_mode)
                res["reqId"] = req_id
                print(json.dumps(res, ensure_ascii=False), flush=True)
            except Exception as exc:
                err_id = None
                try:
                    err_id = json.loads(line).get("reqId")
                except Exception:
                    pass
                print(json.dumps({"success": False, "reqId": err_id, "error": str(exc)}, ensure_ascii=False), flush=True)
        return

    if args.batch:
        with open(args.batch, "r", encoding="utf-8") as f:
            items: List[Dict[str, str]] = json.load(f)
        results: Dict[str, Any] = {}
        for item in items:
            art_id = str(item.get("id", ""))
            img_path = str(item.get("path", ""))
            if not art_id:
                continue
            try:
                results[art_id] = extract_fingerprint(img_path)
            except Exception as exc:
                results[art_id] = {"success": False, "error": str(exc)}
        print(json.dumps({"success": True, "results": results}, ensure_ascii=False))
        return

    if args.image:
        try:
            res = extract_fingerprint(args.image, include_probe_variants=bool(args.probe))
            print(json.dumps(res, ensure_ascii=False))
        except Exception as exc:
            print(json.dumps({"success": False, "error": str(exc)}, ensure_ascii=False))
            sys.exit(1)
        return

    print(json.dumps({"success": False, "error": "Thiếu tham số --image hoặc --batch"}, ensure_ascii=False))
    sys.exit(1)


if __name__ == "__main__":
    main()
