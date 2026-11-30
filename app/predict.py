"""Dự đoán nhãn rác từ một ảnh (ViT-B/16 + Logistic Regression) và ánh xạ sang nhóm phân loại tại nguồn."""
import json
import sys
from pathlib import Path

import joblib
import torch
from PIL import ImageOps

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import modules.classify as clf
import modules.data_prep as prep
import modules.extract as ex

RECYCLE = "Chất thải có khả năng tái sử dụng, tái chế"
FOOD = "Chất thải thực phẩm"
OTHER = "Chất thải rắn sinh hoạt khác"
HAZARD = "Chất thải nguy hại, cần thu gom riêng"

# Nhãn của mô hình -> (tên tiếng Việt, nhóm phân loại). Sửa quy tắc ánh xạ tại đây.
CLASSES = {
    "battery": ("Pin", HAZARD),
    "biological": ("Rác hữu cơ", FOOD),
    "brown-glass": ("Thủy tinh nâu", RECYCLE),
    "cardboard": ("Bìa carton", RECYCLE),
    "clothes": ("Quần áo", RECYCLE),
    "green-glass": ("Thủy tinh xanh", RECYCLE),
    "metal": ("Kim loại", RECYCLE),
    "paper": ("Giấy", RECYCLE),
    "plastic": ("Nhựa", RECYCLE),
    "shoes": ("Giày dép", RECYCLE),
    "trash": ("Rác khác", OTHER),
    "white-glass": ("Thủy tinh trong", RECYCLE),
}


def load_models():
    """Nạp backbone ViT-B/16 và bộ phân loại notebook 06 đã bàn giao (kiểm tra checksum trước)."""
    results = ROOT / "artifacts" / "results" / "classify_deep"
    handoff = json.loads((results / "handoff.json").read_text(encoding="utf-8"))
    record = handoff["candidates"]["lr_vit_b16"]
    path = ROOT / record["path"]
    if clf.file_sha256(path) != record["sha256"]:
        raise ValueError(f"Checksum không khớp: {path.name}")

    device = ex.get_device()
    backbone, _, _ = ex.build_backbone("vit_b16", device)
    return {
        "cfg": ex.load_config(),
        "device": device,
        "backbone": backbone,
        "classifier": joblib.load(path),
        "id2label": {i: name for name, i in handoff["label2id"].items()},
    }


def load_image(source):
    """Đọc ảnh (đường dẫn hoặc file tải lên) -> PIL RGB, xoay đúng chiều theo EXIF."""
    return ImageOps.exif_transpose(prep.load_rgb(source))


def embed(img, models):
    """Vector ViT-B/16 của một ảnh, tiền xử lý giống notebook 04."""
    cfg = models["cfg"]
    x = ex._to_tensor(ex._resize(img, cfg["img_size"]), cfg).unsqueeze(0).to(models["device"])
    with torch.inference_mode():
        return models["backbone"](x).float().cpu().numpy()


def predict(img, models):
    """Danh sách (nhãn, xác suất) của 12 lớp, xếp từ cao xuống thấp."""
    classifier = models["classifier"]
    proba = classifier.predict_proba(embed(img, models))[0]
    pairs = [(models["id2label"][int(c)], float(p)) for c, p in zip(classifier.classes_, proba)]
    return sorted(pairs, key=lambda pair: pair[1], reverse=True)
