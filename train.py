"""
تدريب مميّز رجل/امرأة على صور كاميرتك (dataset/male و dataset/female).

    python train.py

يطلع ملف gender_head.pt، و counter.py يستخدمه تلقائياً بعدين.
الطريقة: ناخذ خصائص CLIP الكبير لكل صورة (الجسم + الرأس) وندرّب عليها طبقة بسيطة.
يكفي 30+ صورة لكل نوع، وكل ما زادت الصور (خصوصاً العبايات من زاوية كاميرتك) زادت الدقة.
"""
import argparse
from pathlib import Path

import cv2
import numpy as np
import torch

from counter import TRAINED_HEAD, GenderClassifier


def load_images(folder):
    imgs, names = [], []
    for f in sorted(Path(folder).glob("*.jpg")):
        im = cv2.imread(str(f))
        if im is not None and im.shape[0] > 10 and im.shape[1] > 10:
            imgs.append(im)
            names.append(f.name)
    return imgs, names


@torch.no_grad()
def embed(clf, imgs, bs=32):
    out = []
    for i in range(0, len(imgs), bs):
        fb, fh = clf.features(imgs[i:i + bs])
        out.append(torch.cat([fb, fh], 1).cpu())
    return torch.cat(out)


def fit(x, y, epochs=300, wd=1e-3):
    """انحدار لوجستي بأوزان متوازنة بين الرجال والنساء."""
    w = torch.zeros(x.shape[1], requires_grad=True)
    b = torch.zeros(1, requires_grad=True)
    pos = y.sum().clamp(min=1)
    neg = (1 - y).sum().clamp(min=1)
    lossf = torch.nn.BCEWithLogitsLoss(pos_weight=neg / pos)
    opt = torch.optim.Adam([w, b], lr=0.05, weight_decay=wd)
    for _ in range(epochs):
        opt.zero_grad()
        loss = lossf(x @ w * 10 + b, y)
        loss.backward()
        opt.step()
    return (w.detach() * 10), float(b.detach())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="dataset")
    p.add_argument("--clip", default="ViT-L-14")
    p.add_argument("--clip-weights", default="datacomp_xl_s13b_b90k")
    a = p.parse_args()

    male, _ = load_images(Path(a.data) / "male")
    female, _ = load_images(Path(a.data) / "female")
    print(f"[i] صور الرجال: {len(male)}   صور النساء: {len(female)}")
    if len(male) < 10 or len(female) < 10:
        print("[!] تحتاج 10 صور على الأقل لكل نوع (والأفضل 50+). اجمع أكثر وفرزها بـ label_tool.py")
        return

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    clf = GenderClassifier(dev, a.clip, a.clip_weights, 0.6, use_trained=False)
    x = torch.cat([embed(clf, male), embed(clf, female)]).float()
    y = torch.cat([torch.zeros(len(male)), torch.ones(len(female))])

    # تقييم: نخبي 20% من الصور ونشوف هل يعرفها (5 مرات بتقسيمات مختلفة)
    g = torch.Generator().manual_seed(0)
    accs_m, accs_f = [], []
    for k in range(5):
        idx = torch.randperm(len(y), generator=g)
        n_te = max(2, len(y) // 5)
        te, tr = idx[:n_te], idx[n_te:]
        w, b = fit(x[tr], y[tr])
        pred = (torch.sigmoid(x[te] @ w + b) >= 0.5).float()
        ym = y[te] == 0
        yf = y[te] == 1
        if ym.any():
            accs_m.append(float((pred[ym] == 0).float().mean()))
        if yf.any():
            accs_f.append(float((pred[yf] == 1).float().mean()))
    print(f"[i] الدقة المتوقعة على صور جديدة:  رجال {np.mean(accs_m)*100:.0f}%   نساء {np.mean(accs_f)*100:.0f}%")

    w, b = fit(x, y)
    torch.save({"w": w, "b": b, "arch": a.clip, "weights": a.clip_weights,
                "n_male": len(male), "n_female": len(female)}, TRAINED_HEAD)
    print(f"[i] انحفظ النموذج المدرّب: {TRAINED_HEAD}")
    print("[i] شغّل counter.py عادي وبيستخدمه تلقائياً.")


if __name__ == "__main__":
    main()
