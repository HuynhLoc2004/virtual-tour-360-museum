import hashlib
import json
import os
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

PROMPTS: List[Tuple[str, bool, str]] = [
    ("a 2D architectural floor plan, building blueprint, or indoor museum map diagram", True, "sơ đồ mặt bằng kiến trúc"),
    ("an indoor facility map showing rooms, corridors, or event layout", True, "bản đồ khu vực nội bộ"),
    ("a portrait photo, selfie, or ID photo of a person", False, "ảnh chân dung / ảnh thẻ cá nhân"),
    ("a text document, resume, CV, invoice, form, or article page", False, "tài liệu văn bản / CV / biểu mẫu"),
    ("a real-world photograph of a building exterior, street, room interior, or nature", False, "ảnh chụp thực tế"),
    ("a screenshot of a website, mobile app, software UI, code editor, or chart", False, "ảnh chụp màn hình giao diện / biểu đồ"),
    ("a logo, cartoon character, meme, food photo, animal, or product photo", False, "ảnh minh họa / logo / vật thể"),
]

REPO_ID = "Xenova/clip-vit-base-patch32"
CLIP_MEAN = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32).reshape(3, 1, 1)
CLIP_STD = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32).reshape(3, 1, 1)
CACHE_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".clip_floorplan_text_embeds.npz")

_vision_session: Optional[Any] = None


def _prompt_hash() -> str:
    payload = json.dumps([p[0] for p in PROMPTS], ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def _pick_embed_output(outputs: List[Any], out_names: List[str], preferred_key: str) -> np.ndarray:
    for idx, name in enumerate(out_names):
        if preferred_key in name.lower():
            return np.asarray(outputs[idx], dtype=np.float32)
    for arr in outputs:
        np_arr = np.asarray(arr, dtype=np.float32)
        if np_arr.ndim == 2 and np_arr.shape[-1] == 512:
            return np_arr
    return np.asarray(outputs[0], dtype=np.float32)


def _hf_download_cached(filename: str) -> str:
    from huggingface_hub import hf_hub_download

    try:
        return hf_hub_download(repo_id=REPO_ID, filename=filename, local_files_only=True)
    except Exception:
        return hf_hub_download(repo_id=REPO_ID, filename=filename)


def _get_text_embeddings() -> np.ndarray:
    cur_hash = _prompt_hash()
    if os.path.exists(CACHE_PATH):
        try:
            data = np.load(CACHE_PATH)
            if str(data["prompt_hash"].item()) == cur_hash:
                return np.asarray(data["text_embeds"], dtype=np.float32)
        except Exception:
            pass

    import onnxruntime as ort
    from tokenizers import Tokenizer

    tok_path = _hf_download_cached("tokenizer.json")
    txt_onnx_path = _hf_download_cached("onnx/text_model_quantized.onnx")

    tok = Tokenizer.from_file(tok_path)
    eos_id = tok.token_to_id("<|endoftext|>")
    pad_id = eos_id if eos_id is not None else 49407
    tok.enable_truncation(max_length=77)
    tok.enable_padding(length=77, pad_id=pad_id)

    texts = [p[0] for p in PROMPTS]
    encodings = tok.encode_batch(texts)
    input_ids = np.array([e.ids for e in encodings], dtype=np.int64)
    attention_mask = np.array([e.attention_mask for e in encodings], dtype=np.int64)

    txt_sess = ort.InferenceSession(txt_onnx_path, providers=["CPUExecutionProvider"])
    in_names = {inp.name for inp in txt_sess.get_inputs()}
    feeds: Dict[str, Any] = {"input_ids": input_ids}
    if "attention_mask" in in_names:
        feeds["attention_mask"] = attention_mask

    out_names = [o.name for o in txt_sess.get_outputs()]
    outputs = txt_sess.run(None, feeds)
    embeds = _pick_embed_output(outputs, out_names, "text_embeds")
    norms = np.linalg.norm(embeds, axis=-1, keepdims=True)
    embeds = embeds / np.maximum(norms, 1e-12)

    np.savez(CACHE_PATH, prompt_hash=np.array(cur_hash), text_embeds=embeds)
    return embeds


def _get_vision_session():
    global _vision_session
    if _vision_session is not None:
        return _vision_session

    import onnxruntime as ort

    vis_onnx_path = _hf_download_cached("onnx/vision_model_quantized.onnx")
    _vision_session = ort.InferenceSession(vis_onnx_path, providers=["CPUExecutionProvider"])
    return _vision_session


def _preprocess_image(image_path: str) -> np.ndarray:
    with Image.open(image_path) as im:
        if im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info):
            rgba = im.convert("RGBA")
            bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
            rgb = Image.alpha_composite(bg, rgba).convert("RGB")
        else:
            rgb = im.convert("RGB")

        w, h = rgb.size
        short_side = min(w, h)
        scale = 224.0 / float(max(1, short_side))
        nw = max(224, int(round(w * scale)))
        nh = max(224, int(round(h * scale)))
        resized = rgb.resize((nw, nh), Image.Resampling.BICUBIC)

        left = max(0, (nw - 224) // 2)
        top = max(0, (nh - 224) // 2)
        cropped = resized.crop((left, top, left + 224, top + 224))

    arr = np.asarray(cropped, dtype=np.float32) / 255.0
    chw = np.transpose(arr, (2, 0, 1))
    normed = (chw - CLIP_MEAN) / CLIP_STD
    return np.expand_dims(normed, axis=0).astype(np.float32)


def classify_is_floorplan(image_path: str) -> Dict[str, Any]:
    """Phân loại ngữ nghĩa Zero-Shot CLIP (offline sau lần tải model đầu tiên)."""
    try:
        text_embeds = _get_text_embeddings()
        vis_sess = _get_vision_session()
        pixel_values = _preprocess_image(image_path)

        in_name = vis_sess.get_inputs()[0].name
        out_names = [o.name for o in vis_sess.get_outputs()]
        outputs = vis_sess.run(None, {in_name: pixel_values})
        img_embed = _pick_embed_output(outputs, out_names, "image_embeds")
        img_embed = img_embed / np.maximum(np.linalg.norm(img_embed, axis=-1, keepdims=True), 1e-12)

        logits = 100.0 * (img_embed @ text_embeds.T)[0]
        logits = logits - np.max(logits)
        exp_l = np.exp(logits)
        probs = exp_l / np.sum(exp_l)

        floor_plan_prob = float(probs[0] + probs[1])
        top_idx = int(np.argmax(probs))
        top_label, _, top_label_vi = PROMPTS[top_idx]
        top_prob = float(probs[top_idx])

        is_fp = floor_plan_prob >= 0.45
        if not is_fp and top_idx >= 2:
            reason = (
                f"AI thị giác nhận diện nội dung ảnh là {top_label_vi} "
                f"({int(round(top_prob * 100))}%), không phải sơ đồ mặt bằng 2D."
            )
        elif not is_fp:
            reason = (
                f"AI thị giác đánh giá xác suất là sơ đồ mặt bằng quá thấp "
                f"({int(round(floor_plan_prob * 100))}%)."
            )
        else:
            reason = ""

        return {
            "isFloorPlan": is_fp,
            "floorPlanProb": floor_plan_prob,
            "topLabel": top_label,
            "topLabelVi": top_label_vi,
            "topProb": top_prob,
            "reason": reason,
        }
    except Exception as exc:
        return {
            "isFloorPlan": True,
            "skipped": True,
            "floorPlanProb": 1.0,
            "topLabel": "",
            "topLabelVi": "",
            "topProb": 0.0,
            "reason": f"clip_skipped: {exc}",
        }
