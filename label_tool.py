"""
أداة فرز الصور: تعرض صور الأشخاص اللي جمعها counter.py وأنت تحدد رجل أو امرأة.

    python label_tool.py

المفاتيح:
    m = رجل        w = امرأة (woman)
    d = احذف الصورة (مو واضحة / مو شخص)
    s = تخطّي       u = تراجع عن آخر قرار       q = خروج
الصور تنتقل من dataset/unsorted إلى dataset/male أو dataset/female
"""
import argparse
import shutil
from pathlib import Path

import cv2
import numpy as np


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="dataset")
    a = p.parse_args()
    root = Path(a.data)
    src = root / "unsorted"
    dirs = {"m": root / "male", "w": root / "female", "d": root / "_deleted"}
    for d in dirs.values():
        d.mkdir(parents=True, exist_ok=True)

    files = sorted(src.glob("*.jpg"))
    if not files:
        print(f"ما فيه صور في {src}. شغّل counter.py مع --save-crops {src} أول.")
        return

    history, i = [], 0
    win = "Label: m=man  w=woman  d=delete  s=skip  u=undo  q=quit"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    while i < len(files):
        f = files[i]
        if not f.exists():
            i += 1
            continue
        img = cv2.imread(str(f))
        if img is None:
            i += 1
            continue
        h, w = img.shape[:2]
        s = 500 / h
        img = cv2.resize(img, (max(1, int(w * s)), 500))
        canvas = np.zeros((560, max(img.shape[1], 420), 3), np.uint8)
        canvas[:500, :img.shape[1]] = img
        nm = len(list(dirs["m"].glob("*.jpg")))
        nw = len(list(dirs["w"].glob("*.jpg")))
        cv2.putText(canvas, f"{i + 1}/{len(files)}   man: {nm}   woman: {nw}", (10, 540),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        cv2.imshow(win, canvas)
        k = chr(cv2.waitKey(0) & 0xFF).lower()
        if k == "q":
            break
        if k == "s":
            i += 1
        elif k in dirs:
            dst = dirs[k] / f.name
            shutil.move(str(f), dst)
            history.append((dst, f))
            i += 1
        elif k == "u" and history:
            dst, orig = history.pop()
            shutil.move(str(dst), orig)
            i = max(0, files.index(orig))
    cv2.destroyAllWindows()
    print(f"رجال: {len(list(dirs['m'].glob('*.jpg')))}   نساء: {len(list(dirs['w'].glob('*.jpg')))}")
    print("لما يصير عندك كفاية صور شغّل:  python train.py")


if __name__ == "__main__":
    main()
