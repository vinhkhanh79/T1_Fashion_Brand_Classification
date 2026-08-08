"""
Demo Gradio — Nhận diện loại trang phục & thương hiệu
======================================================
Chạy sau khi đã huấn luyện xong 2 notebook và có các file:
  - checkpoints/mini_resnet.pt          (từ notebook 01)
  - checkpoints/brand_resnet50.pt       (từ notebook 02)
  - results_brand/brand_classes.json    (từ notebook 02)

Cách chạy:
  pip install gradio torch torchvision pillow
  python app.py
Trên Colab: thêm demo.launch(share=True) để có link public demo trước lớp.
"""

import json
import os

import gradio as gr
import torch
import torch.nn as nn
from torchvision import transforms, models
from PIL import Image, ImageOps

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

APP_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(APP_DIR)

CLOTHING_CKPT = os.path.join(PROJECT_ROOT, "checkpoints", "mini_resnet.pt")
BRAND_CKPT = os.path.join(PROJECT_ROOT, "checkpoints", "brand_resnet50.pt")
BRAND_CLASSES_PATH = os.path.join(PROJECT_ROOT, "results_brand", "brand_classes.json")

CLOTHING_CLASSES = ["T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
                     "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"]

FASHION_MNIST_MEAN, FASHION_MNIST_STD = 0.2860, 0.3530
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


# ------------------------------------------------------------------
# Kiến trúc mô hình (phải khớp với notebook đã huấn luyện)
# ------------------------------------------------------------------
class ResidualBlock(nn.Module):
    def __init__(self, cin, cout, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(cin, cout, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(cout)
        self.relu = nn.ReLU(inplace=True)
        self.shortcut = nn.Identity()
        if stride != 1 or cin != cout:
            self.shortcut = nn.Sequential(
                nn.Conv2d(cin, cout, 1, stride=stride, bias=False), nn.BatchNorm2d(cout)
            )

    def forward(self, x):
        identity = self.shortcut(x)
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += identity
        return self.relu(out)


class MiniResNet(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1, bias=False), nn.BatchNorm2d(32), nn.ReLU(inplace=True)
        )
        self.layer1 = nn.Sequential(ResidualBlock(32, 32), ResidualBlock(32, 32))
        self.layer2 = nn.Sequential(ResidualBlock(32, 64, stride=2), ResidualBlock(64, 64))
        self.layer3 = nn.Sequential(ResidualBlock(64, 128, stride=2), ResidualBlock(128, 128))
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(nn.Dropout(0.3), nn.Linear(128, num_classes))

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.pool(x).flatten(1)
        return self.fc(x)


def build_brand_model(num_classes):
    model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
    in_feats = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Dropout(0.4),
        nn.Linear(in_feats, 256), nn.ReLU(inplace=True), nn.Dropout(0.3),
        nn.Linear(256, num_classes),
    )
    return model


# ------------------------------------------------------------------
# Nạp mô hình (lazy — chỉ nạp khi file checkpoint tồn tại)
# ------------------------------------------------------------------
clothing_model = None
brand_model = None
idx_to_brand = {}

if os.path.exists(CLOTHING_CKPT):
    clothing_model = MiniResNet(num_classes=len(CLOTHING_CLASSES))
    clothing_model.load_state_dict(torch.load(CLOTHING_CKPT, map_location=DEVICE))
    clothing_model.eval().to(DEVICE)

if os.path.exists(BRAND_CLASSES_PATH):
    with open(BRAND_CLASSES_PATH, "r", encoding="utf-8") as f:
        idx_to_brand = {int(k): v for k, v in json.load(f).items()}

if os.path.exists(BRAND_CKPT) and idx_to_brand:
    brand_model = build_brand_model(len(idx_to_brand))
    brand_model.load_state_dict(torch.load(BRAND_CKPT, map_location=DEVICE))
    brand_model.eval().to(DEVICE)


# ------------------------------------------------------------------
# Transform cho từng mô hình
# ------------------------------------------------------------------
clothing_transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((FASHION_MNIST_MEAN,), (FASHION_MNIST_STD,)),
])


def preprocess_clothing_image(image: Image.Image):
    img = image.convert("RGB")
    img = img.resize((128, 128), Image.Resampling.LANCZOS)
    gray = ImageOps.grayscale(img)
    gray = ImageOps.autocontrast(gray)
    width, height = gray.size
    size = min(width, height)
    left = (width - size) // 2
    top = (height - size) // 2
    gray = gray.crop((left, top, left + size, top + size))
    gray = gray.resize((28, 28), Image.Resampling.LANCZOS)
    return gray

def preprocess_brand_image(image: Image.Image):
    img = ImageOps.exif_transpose(image).convert("RGB")
    img = ImageOps.autocontrast(img)
    return img


brand_transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])


def topk_to_label_dict(probs, class_names, k=3):
    top = torch.topk(probs, k=min(k, len(class_names)))
    return {class_names[i]: float(p) for p, i in zip(top.values.tolist(), top.indices.tolist())}


@torch.no_grad()
def predict_clothing(image: Image.Image):
    if clothing_model is None:
        return {"⚠ Chưa tìm thấy checkpoints/mini_resnet.pt — hãy chạy notebook 01 trước.": 1.0}
    processed = preprocess_clothing_image(image)
    x = clothing_transform(processed).unsqueeze(0).to(DEVICE)
    logits = clothing_model(x)
    probs = torch.softmax(logits, dim=1).squeeze(0).cpu()
    return topk_to_label_dict(probs, CLOTHING_CLASSES, k=5)


@torch.no_grad()
def predict_brand(image: Image.Image):
    if brand_model is None:
        return {"⚠ Chưa tìm thấy checkpoints/brand_resnet50.pt — hãy chạy notebook 02 trước.": 1.0}

    base_img = preprocess_brand_image(image)
    variants = [base_img, ImageOps.mirror(base_img)]
    logits_list = []
    for variant in variants:
        x = brand_transform(variant).unsqueeze(0).to(DEVICE)
        logits_list.append(brand_model(x))

    logits = torch.stack(logits_list, dim=0).mean(dim=0)
    probs = torch.softmax(logits, dim=1).squeeze(0).cpu()
    names = [idx_to_brand[i] for i in range(len(idx_to_brand))]
    return topk_to_label_dict(probs, names, k=5)


def predict_both(image: Image.Image):
    if image is None:
        return {}, {}
    return predict_clothing(image), predict_brand(image)


# ------------------------------------------------------------------
# Giao diện Gradio
# ------------------------------------------------------------------
with gr.Blocks(title="Fashion Product & Brand Classification") as demo:
    gr.Markdown(
        "# 👕 Nhận diện loại trang phục & thương hiệu\n"
        "Đồ án T1 — Deep Learning-Based Fashion Product and Brand Classification.\n\n"
        "Tải lên **một ảnh** để xem đồng thời: (1) dự đoán **loại trang phục** "
        "(mô hình Mini-ResNet huấn luyện trên Fashion-MNIST), và (2) dự đoán "
        "**thương hiệu** (mô hình ResNet50 fine-tune trên ảnh sản phẩm thực).\n\n"
        "*Lưu ý:* mô hình loại trang phục được huấn luyện trên ảnh grayscale 28×28 kiểu "
        "Fashion-MNIST (không nền, đối tượng trung tâm) nên sẽ chính xác nhất với ảnh có "
        "bố cục tương tự; mô hình thương hiệu được huấn luyện trên ảnh sản phẩm thực nên "
        "phù hợp với ảnh chụp sản phẩm thời trang thật."
    )

    with gr.Row():
        with gr.Column(scale=1):
            image_input = gr.Image(type="pil", label="Ảnh trang phục / sản phẩm")
            predict_btn = gr.Button("Dự đoán", variant="primary")
        with gr.Column(scale=1):
            clothing_output = gr.Label(num_top_classes=5, label="Loại trang phục (top-5)")
            brand_output = gr.Label(num_top_classes=5, label="Thương hiệu (top-5)")

    predict_btn.click(fn=predict_both, inputs=image_input, outputs=[clothing_output, brand_output])
    image_input.change(fn=predict_both, inputs=image_input, outputs=[clothing_output, brand_output])

    gr.Markdown(
        "---\n"
        f"Trạng thái mô hình: loại trang phục {'✅ đã nạp' if clothing_model else '❌ chưa có checkpoint'} · "
        f"thương hiệu {'✅ đã nạp' if brand_model else '❌ chưa có checkpoint'}"
    )

if __name__ == "__main__":
    # Trên Colab, đổi thành demo.launch(share=True) để lấy link public demo trước lớp.
    demo.launch()
