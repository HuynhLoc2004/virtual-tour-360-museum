import sys
import json
import math
import cv2
import numpy as np


def resize_max(img, max_dim=720):
    h, w = img.shape[:2]
    scale = max_dim / float(max(h, w))
    if scale < 1.0:
        return cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    return img


def verify_frame(curr_path: str, prev_path: str = None, live_mode: bool = False):
    img = cv2.imread(curr_path, cv2.IMREAD_COLOR)
    if img is None:
        return {
            "passed": False,
            "is_usable": False,
            "score": 0,
            "checks": {
                "sharpness": {"passed": False, "value": 0, "label": "Không đọc được ảnh"},
                "brightness": {"passed": False, "value": 0, "label": "Lỗi tệp ảnh"},
                "features": {"passed": False, "count": 0, "label": "Không có đặc trưng"},
            },
            "feedback": "Không thể đọc tệp ảnh hợp lệ. Vui lòng chọn ảnh JPG/PNG/WebP đúng định dạng.",
        }

    orig_h, orig_w = img.shape[:2]
    if min(orig_w, orig_h) < 320:
        return {
            "passed": False,
            "is_usable": False,
            "score": 20,
            "width": orig_w,
            "height": orig_h,
            "checks": {
                "sharpness": {"passed": False, "value": 0, "label": "Độ phân giải quá thấp"},
                "brightness": {"passed": True, "value": 120, "label": "Chưa kiểm tra"},
                "features": {"passed": False, "count": 0, "label": "Ảnh quá nhỏ"},
            },
            "feedback": f"Độ phân giải ảnh quá thấp ({orig_w}x{orig_h}), yêu cầu tối thiểu 320px.",
        }

    small = resize_max(img, 960 if live_mode else 720)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    if live_mode:
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        gray_feat = clahe.apply(gray)
    else:
        gray_feat = gray

    # 1. Sharpness (Laplacian variance)
    lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    sharp_min = 10.0 if live_mode else 18.0
    sharp_ok = lap_var >= sharp_min
    sharp_score = min(100, int(round(min(lap_var, 180.0) / 180.0 * 100)))

    # 2. Brightness (mean luminance)
    mean_luma = float(np.mean(gray))
    luma_min = 12.0 if live_mode else 20.0
    luma_max = 248.0 if live_mode else 245.0
    bright_ok = luma_min <= mean_luma <= luma_max
    bright_label = (
        "Ánh sáng đạt chuẩn"
        if bright_ok
        else ("Ảnh quá tối" if mean_luma < luma_min else "Ảnh bị cháy sáng")
    )

    # 3. SIFT features
    sift = cv2.SIFT_create(nfeatures=1500 if live_mode else 800)
    kps, descs = sift.detectAndCompute(gray_feat, None)
    feat_count = len(kps) if kps is not None else 0
    feat_min = 15 if live_mode else 25
    feat_ok = feat_count >= feat_min and descs is not None

    checks = {
        "sharpness": {
            "passed": sharp_ok,
            "value": round(lap_var, 1),
            "label": "Độ nét đạt chuẩn" if sharp_ok else "Ảnh bị mờ/nhòe",
        },
        "brightness": {
            "passed": bright_ok,
            "value": round(mean_luma, 1),
            "label": bright_label,
        },
        "features": {
            "passed": feat_ok,
            "count": feat_count,
            "label": "Góc phòng rõ nét" if feat_ok else "Thiếu chi tiết đặc trưng",
        },
    }

    reasons = []
    if not sharp_ok:
        reasons.append(f"ảnh quá mờ (độ nét {lap_var:.1f} < {int(sharp_min)})")
    if not bright_ok:
        reasons.append(bright_label.lower())
    if not feat_ok:
        reasons.append(f"quá ít điểm đặc trưng ({feat_count} điểm)")

    # 4. Pairwise overlap & alignment check against previous frame
    overlap_ok = True
    if prev_path:
        prev_img = cv2.imread(prev_path, cv2.IMREAD_COLOR)
        if prev_img is not None:
            prev_small = resize_max(prev_img, 960 if live_mode else 720)
            prev_gray = cv2.cvtColor(prev_small, cv2.COLOR_BGR2GRAY)
            if live_mode:
                prev_gray_feat = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(prev_gray)
            else:
                prev_gray_feat = prev_gray
            kps_p, descs_p = sift.detectAndCompute(prev_gray_feat, None)

            inliers = 0
            roll_deg = 0.0
            dy_ratio = 0.0

            if descs_p is not None and descs is not None and len(descs_p) >= 6 and len(descs) >= 6:
                bf = cv2.BFMatcher(cv2.NORM_L2)
                raw_matches = bf.knnMatch(descs_p, descs, k=2)
                ratio_thresh = 0.78 if live_mode else 0.75
                good = []
                for pair in raw_matches:
                    if len(pair) == 2 and pair[0].distance < ratio_thresh * pair[1].distance:
                        good.append(pair[0])

                if len(good) >= (6 if live_mode else 8):
                    pts_p = np.float32([kps_p[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
                    pts_c = np.float32([kps[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
                    if live_mode:
                        # 3D camera rotation induces perspective homography, not flat 2D affine
                        H, mask = cv2.findHomography(pts_p, pts_c, cv2.RANSAC, 10.0)
                        if H is not None and mask is not None:
                            inliers = int(mask.ravel().sum())
                            roll_deg = abs(math.degrees(math.atan2(float(H[1, 0]), float(H[0, 0]))))
                        else:
                            inliers = 0
                    else:
                        M, mask = cv2.estimateAffinePartial2D(
                            pts_p, pts_c, method=cv2.RANSAC, ransacReprojThreshold=6.0
                        )
                        if M is not None and mask is not None:
                            inliers = int(mask.ravel().sum())
                            roll_deg = abs(math.degrees(math.atan2(float(M[1, 0]), float(M[0, 0]))))
                            dy_ratio = abs(float(M[1, 2])) / float(max(1, small.shape[0]))
                        else:
                            inliers = 0
                else:
                    inliers = len(good)

            min_inliers = 5 if live_mode else 10
            max_roll = 35.0 if live_mode else 20.0
            if inliers < min_inliers:
                overlap_ok = False
                overlap_label = f"Lệch góc / không khớp ảnh trước ({inliers} điểm)"
                reasons.append(
                    f"lệch góc hoặc không trùng khớp vùng giao thoa với ảnh trước (chỉ khớp {inliers} điểm)"
                )
            elif roll_deg > max_roll:
                overlap_ok = False
                overlap_label = f"Nghiêng trục quá mức ({roll_deg:.1f}°)"
                reasons.append(f"ảnh bị nghiêng trục {roll_deg:.1f}° so với ảnh trước")
            elif (not live_mode) and dy_ratio > 0.32:
                overlap_ok = False
                overlap_label = f"Lệch cao độ dọc ({dy_ratio*100:.0f}%)"
                reasons.append("ảnh bị lệch cao độ dọc quá mức so với ảnh trước")
            else:
                overlap_label = f"Liền mạch ({inliers} điểm khớp)"

            checks["overlap"] = {
                "passed": overlap_ok,
                "match_count": inliers,
                "roll_deg": round(roll_deg, 1),
                "dy_ratio": round(dy_ratio, 3),
                "label": overlap_label,
            }

    passed = sharp_ok and bright_ok and feat_ok and overlap_ok
    score = sharp_score if passed else max(15, min(65, sharp_score // 2))
    if not overlap_ok:
        score = min(score, 35)

    feedback = (
        f"Góc phòng đạt chuẩn ({orig_w}x{orig_h}), sẵn sàng ghép nối."
        if passed
        else "Ảnh không đạt chuẩn: " + "; ".join(reasons) + "."
    )

    return {
        "passed": passed,
        "is_usable": passed,
        "score": score,
        "width": orig_w,
        "height": orig_h,
        "checks": checks,
        "feedback": feedback,
    }


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(json.dumps({"passed": False, "is_usable": False, "score": 0, "feedback": "Thiếu đường dẫn ảnh"}))
        sys.exit(1)

    args = sys.argv[1:]
    live_mode = "--live" in args
    pos_args = [a for a in args if a != "--live"]
    curr = pos_args[0]
    prev = pos_args[1] if len(pos_args) >= 2 and pos_args[1] else None
    try:
        result = verify_frame(curr, prev, live_mode=live_mode)
        print(json.dumps(result, ensure_ascii=False))
    except Exception as e:
        print(json.dumps({"passed": False, "is_usable": False, "score": 0, "feedback": f"Lỗi kiểm tra ảnh: {str(e)}"}, ensure_ascii=False))
        sys.exit(1)
