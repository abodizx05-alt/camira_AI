"""
عدّاد حضور المؤتمر
------------------
- يكتشف الأشخاص بـ YOLO ويتتبعهم ويعطي كل شخص رقم.
- خط وهمي على الباب: اللي يقطعه باتجاه الدخول = داخل، وبالعكس = طالع.
- يميّز رجل / امرأة من اللبس السعودي (ثوب، شماغ، غترة، بشت / عباية، طرحة، نقاب)
  بنموذج CLIP الكبير (ViT-L-14)، ومهيّأ لكاميرا فوق الباب تصوّر من فوق.
  لو ما تأكد إنها امرأة يعتبره رجل (ما فيه "غير محدد").
- التصنيف يشتغل في خيط منفصل عشان ما يبطّئ الصورة.
- لو ضاع الشخص وانعطى رقم جديد، يرجع يربطه بحالته القديمة (ما يضيع العد).
- يعيد الاتصال بالكاميرا تلقائياً لو انقطع البث.

التشغيل:
    python counter.py                       # كاميرا اللابتوب
    python counter.py --source video.mp4    # فيديو مسجل
    python counter.py --source http://IP:8080/video   # كاميرا الجوال
    python counter.py --pick-line           # تحدد خط الباب بالماوس
مفاتيح أثناء التشغيل:  q = خروج   f = اعكس اتجاه الدخول/الخروج   r = تصفير العداد
"""
import argparse
import csv
import json
import queue
import threading
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import open_clip
import torch
from PIL import Image, ImageDraw, ImageFont
from ultralytics import YOLO

try:
    import arabic_reshaper
    from bidi.algorithm import get_display

    def ar(text: str) -> str:
        return get_display(arabic_reshaper.reshape(text))
except ImportError:
    def ar(text: str) -> str:
        return text

HERE = Path(__file__).resolve().parent

# --------------------------------------------------------------------------
# أوصاف اللبس (CLIP يفهم الإنجليزي أفضل) — فيها لقطات من فوق لكاميرا الباب
# --------------------------------------------------------------------------
BODY_PROMPTS = {
    "male": [
        "a photo of a Saudi man wearing a white thobe and a red and white checkered shemagh",
        "a photo of a Saudi man wearing a white thobe and a white ghutra with a black igal",
        "a photo of a Saudi man wearing a black bisht cloak over a white thobe with a shemagh on his head",
        "a high angle CCTV photo of a man wearing a white thobe and a red and white shemagh",
        "a top-down security camera photo of a man wearing a white thobe and a white ghutra",
        "a high angle CCTV photo of a man wearing a black bisht over a white thobe and a shemagh",
        "a high angle CCTV photo of a man wearing a shirt and trousers",
        "a photo of a man",
    ],
    "female": [
        "a photo of a Saudi woman wearing a black abaya and a black hijab",
        "a photo of a Saudi woman wearing a black abaya and a niqab covering her face",
        "a photo of a woman wearing a colored abaya and a headscarf",
        "a high angle CCTV photo of a woman wearing a black abaya and a black hijab",
        "a top-down security camera photo of a woman fully covered in a black abaya and a black headscarf",
        "a high angle CCTV photo of a woman wearing a colored abaya and a headscarf",
        "a photo of a woman fully covered in loose black clothing",
        "a photo of a woman",
    ],
}
HEAD_PROMPTS = {
    "male": [
        "a man's head wearing a red and white checkered shemagh with a black igal",
        "a man's head wearing a white ghutra",
        "a view from above of a head covered with a red and white checkered shemagh",
        "a view from above of a head covered with a white ghutra and a black igal",
        "a view from above of a man's head with short hair",
        "a man's face with a beard",
    ],
    "female": [
        "a woman's head covered with a black hijab",
        "a woman wearing a black niqab",
        "a view from above of a head covered with a black hijab",
        "a view from above of a head covered with a black scarf",
        "a view from above of a woman's head covered with a colored headscarf",
        "a woman's face",
    ],
}

GENDER_AR = {"male": "رجل", "female": "امرأة"}
COLORS = {"male": (230, 150, 30), "female": (190, 70, 230)}  # BGR


def pad_square(rgb: np.ndarray) -> Image.Image:
    """يكمّل الصورة لمربع بدل القص، عشان CLIP ما يقص الرأس."""
    h, w = rgb.shape[:2]
    s = max(h, w)
    canvas = np.full((s, s, 3), 127, dtype=np.uint8)
    canvas[(s - h) // 2:(s - h) // 2 + h, (s - w) // 2:(s - w) // 2 + w] = rgb
    return Image.fromarray(canvas)


TRAINED_HEAD = HERE / "gender_head.pt"   # ينتج من train.py


class GenderClassifier:
    def __init__(self, device, arch, weights, head_weight, use_trained=True):
        self.device = device
        self.head_weight = head_weight
        self.arch, self.weights = arch, weights
        self.trained = None
        print(f"[i] تحميل CLIP {arch} ({weights}) ... (أول مرة ينزل الملف)")
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(
            arch, pretrained=weights, device=device)
        self.model.eval()
        if device == "cuda":
            self.model.half()
        self.tok = open_clip.get_tokenizer(arch)
        self.scale = float(self.model.logit_scale.exp().item())
        self.body_txt = self._encode_text(BODY_PROMPTS)
        self.head_txt = self._encode_text(HEAD_PROMPTS)
        if use_trained and TRAINED_HEAD.exists():
            h = torch.load(TRAINED_HEAD, map_location=device)
            if h.get("arch") == arch and h.get("weights") == weights:
                self.trained = (h["w"].float().to(device), float(h["b"]))
                print(f"[i] يستخدم النموذج المدرّب على صورك ({h.get('n_male')} رجل / "
                      f"{h.get('n_female')} امرأة)", flush=True)
            else:
                print("[!] gender_head.pt متدرّب على نموذج CLIP ثاني، بتجاهله", flush=True)

    @torch.no_grad()
    def _encode_text(self, prompts):
        feats = []
        for cls in ("male", "female"):
            t = self.model.encode_text(self.tok(prompts[cls]).to(self.device)).float()
            t = t / t.norm(dim=-1, keepdim=True)
            t = t.mean(0)
            feats.append(t / t.norm())
        return torch.stack(feats)  # [2, D]

    @torch.no_grad()
    def _encode_images(self, pil_list):
        x = torch.stack([self.preprocess(im) for im in pil_list]).to(self.device)
        if self.device == "cuda":
            x = x.half()
        f = self.model.encode_image(x).float()
        return f / f.norm(dim=-1, keepdim=True)

    def features(self, crops_bgr):
        """خصائص CLIP للجسم كامل وللرأس (أعلى 35%)."""
        bodies, heads = [], []
        for c in crops_bgr:
            rgb = cv2.cvtColor(c, cv2.COLOR_BGR2RGB)
            bodies.append(pad_square(rgb))
            heads.append(pad_square(rgb[: max(1, int(rgb.shape[0] * 0.35))]))
        return self._encode_images(bodies), self._encode_images(heads)

    def predict(self, crops_bgr):
        """يرجع احتمال إن الشخص امرأة لكل صورة (0..1)."""
        fb, fh = self.features(crops_bgr)
        if self.trained is not None:  # النموذج المدرّب على صور كاميرتك
            w, b = self.trained
            return torch.sigmoid(torch.cat([fb, fh], 1) @ w + b).cpu().numpy()
        pb = (self.scale * fb @ self.body_txt.T).softmax(-1)[:, 1]
        ph = (self.scale * fh @ self.head_txt.T).softmax(-1)[:, 1]
        p = (1 - self.head_weight) * pb + self.head_weight * ph
        return p.cpu().numpy()


class AsyncClassifier:
    """يشغّل التصنيف في خيط منفصل عشان الصورة ما تعلّق."""

    def __init__(self, clf):
        self.clf = clf
        self.inq = queue.Queue(maxsize=48)
        self.outq = queue.Queue()
        threading.Thread(target=self._loop, daemon=True).start()

    def submit(self, key, crop):
        try:
            self.inq.put_nowait((key, crop))
            return True
        except queue.Full:
            return False

    def _loop(self):
        while True:
            items = [self.inq.get()]
            while len(items) < 16:
                try:
                    items.append(self.inq.get_nowait())
                except queue.Empty:
                    break
            try:
                ps = self.clf.predict([c for _, c in items])
            except Exception as e:  # noqa: BLE001
                print(f"[!] خطأ في التصنيف: {e}")
                for k, c in items:
                    self.outq.put((k, None, c))
                continue
            for (k, c), p in zip(items, ps):
                self.outq.put((k, float(p), c))

    def results(self):
        out = []
        while True:
            try:
                out.append(self.outq.get_nowait())
            except queue.Empty:
                return out


# --------------------------------------------------------------------------
class Track:
    def __init__(self):
        self.side = 0            # أي جهة من الخط (-1 / +1)
        self.p_sum = 0.0         # مجموع احتمالات "امرأة"
        self.n = 0               # عدد العينات المصنّفة
        self.pending = 0         # عينات تنتظر التصنيف
        self.last_sample = -10**9
        self.last_cross = 0.0    # وقت آخر مرة انعد فيها
        self.pos = None          # آخر مكان
        self.last_seen = 0.0     # آخر وقت شفناه

    @property
    def p_female(self):
        return self.p_sum / self.n if self.n else 0.0

    def gender(self, female_thr):
        return "female" if self.n and self.p_female >= female_thr else "male"


class Line:
    def __init__(self, a, b):
        self.a = np.array(a, float)
        self.b = np.array(b, float)
        self.v = self.b - self.a
        self.L = float(np.linalg.norm(self.v)) + 1e-6
        self.n = np.array([-self.v[1], self.v[0]]) / self.L  # اتجاه "الدخول" الافتراضي

    def side(self, p, margin):
        d = p - self.a
        dist = float(np.dot(d, self.n))
        t = float(np.dot(d, self.v)) / (self.L ** 2)
        s = 1 if dist > margin else (-1 if dist < -margin else 0)
        return s, -0.05 <= t <= 1.05


class Camera:
    """
    يقرأ الكاميرا في خيط منفصل ويحتفظ بآخر صورة بس (ما يتراكم تأخير)،
    ويعيد الاتصال تلقائياً لو انقطع البث. ملفات الفيديو تنقرأ فريم فريم بدون تخطي.
    """

    def __init__(self, src, max_side):
        self.src, self.max_side = src, max_side
        self.is_file = isinstance(src, str) and Path(src).is_file()
        self.ended = False
        self.cap = None
        self.frame, self.fid, self.last = None, 0, 0
        self.lock = threading.Lock()
        self.running = True
        if self.is_file:
            self.cap = cv2.VideoCapture(src)
        else:
            threading.Thread(target=self._loop, daemon=True).start()

    def _resize(self, f):
        h, w = f.shape[:2]
        s = self.max_side / max(h, w)
        return cv2.resize(f, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA) if s < 1 else f

    def _loop(self):
        while self.running:
            if self.cap is None:
                self.cap = cv2.VideoCapture(self.src)
                if not self.cap.isOpened():
                    print("[!] ما قدرت أتصل بالكاميرا، أحاول مرة ثانية بعد ثانيتين...", flush=True)
                    self.cap = None
                    time.sleep(2)
                    continue
                self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                print("[i] الكاميرا متصلة", flush=True)
            ok, f = self.cap.read()
            if not ok:
                print("[!] انقطع البث، أعيد الاتصال...", flush=True)
                self.cap.release()
                self.cap = None
                time.sleep(1)
                continue
            f = self._resize(f)
            with self.lock:
                self.frame, self.fid = f, self.fid + 1

    def read(self, wait=0.5):
        """يرجع صورة جديدة، أو None لو ما وصل شي خلال wait ثانية."""
        if self.is_file:
            ok, f = self.cap.read()
            if not ok:
                self.ended = True
                return None
            return self._resize(f)
        t = time.time()
        while time.time() - t < wait:
            with self.lock:
                if self.fid != self.last:
                    self.last = self.fid
                    return self.frame
            time.sleep(0.002)
        return None

    def stop(self):
        self.running = False
        if self.is_file and self.cap is not None:
            self.cap.release()


def pick_line(img):
    pts = []
    win = "Door line"

    def cb(ev, x, y, *_):
        if ev == cv2.EVENT_LBUTTONDOWN and len(pts) < 2:
            pts.append((x, y))

    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(win, cb)
    while True:
        v = img.copy()
        for p in pts:
            cv2.circle(v, p, 7, (0, 255, 255), -1)
        if len(pts) == 2:
            cv2.line(v, pts[0], pts[1], (0, 255, 255), 3)
        cv2.putText(v, "Click 2 points on the door line | ENTER = OK | R = reset | ESC = default",
                    (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        cv2.imshow(win, v)
        k = cv2.waitKey(20) & 0xFF
        if k in (13, 10) and len(pts) == 2:
            break
        if k in (ord("r"), ord("R")):
            pts.clear()
        if k == 27:
            pts.clear()
            break
    cv2.destroyWindow(win)
    return pts if len(pts) == 2 else None


def load_font(size):
    for f in ("C:/Windows/Fonts/tahoma.ttf", "C:/Windows/Fonts/arial.ttf",
              "C:/Windows/Fonts/segoeui.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(f, size)
        except OSError:
            pass
    return ImageFont.load_default()


def tally(events, tracks, thr):
    c = {d: {"male": 0, "female": 0} for d in ("in", "out")}
    for e in events:
        c[e["dir"]][tracks[e["tid"]].gender(thr)] += 1
    return c


def draw(frame, line, visible, tracks, counts, flip, fonts, thr, fps):
    H, W = frame.shape[:2]
    a, b = tuple(line.a.astype(int)), tuple(line.b.astype(int))
    cv2.line(frame, a, b, (0, 255, 255), 3)
    mid = (line.a + line.b) / 2
    tip = mid + line.n * 60 * (-1 if flip else 1)
    cv2.arrowedLine(frame, tuple(mid.astype(int)), tuple(tip.astype(int)), (0, 220, 0), 3, tipLength=0.35)

    labels = []
    for cid, x1, y1, x2, y2 in visible:
        tr = tracks[cid]
        g = tr.gender(thr)
        cv2.rectangle(frame, (x1, y1), (x2, y2), COLORS[g], 2)
        cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
        cv2.circle(frame, (cx, cy), 4, COLORS[g], -1)
        labels.append(((x1, max(0, y1 - 28)), f"#{cid} ", GENDER_AR[g], COLORS[g]))

    ci, co = counts["in"], counts["out"]
    tin, tout = sum(ci.values()), sum(co.values())
    lines = [
        (f"داخل القاعة الآن: {max(0, tin - tout)}", fonts[1], (255, 255, 255)),
        (f"رجال: {max(0, ci['male'] - co['male'])}   |   نساء: {max(0, ci['female'] - co['female'])}",
         fonts[0], (255, 255, 255)),
        (f"دخل: {tin}   |   رجال {ci['male']}   |   نساء {ci['female']}", fonts[0], (120, 255, 120)),
        (f"خرج: {tout}   |   رجال {co['male']}   |   نساء {co['female']}", fonts[0], (120, 180, 255)),
    ]
    pw, ph = 430, 18 + sum(f.size + 14 for _, f, _ in lines)
    x0 = max(0, W - pw - 10)
    roi = frame[10:10 + ph, x0:x0 + pw]
    if roi.size:
        frame[10:10 + ph, x0:x0 + pw] = cv2.addWeighted(roi, 0.35, np.zeros_like(roi), 0.65, 0)

    img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    d = ImageDraw.Draw(img)
    y = 18
    for text, font, color in lines:
        t = ar(text)
        d.text((W - 25 - d.textlength(t, font=font), y), t, font=font, fill=color)
        y += font.size + 14
    for (x, yy), ltr, word, bgr in labels:
        rgb = (bgr[2], bgr[1], bgr[0])
        d.text((x + 2, yy), ltr, font=fonts[0], fill=rgb, stroke_width=2, stroke_fill=(0, 0, 0))
        d.text((x + 2 + d.textlength(ltr, font=fonts[0]), yy), ar(word), font=fonts[0], fill=rgb,
               stroke_width=2, stroke_fill=(0, 0, 0))
    tx, ty = tip.astype(int)
    d.text((int(tx) + 6, int(ty)), ar("دخول"), font=fonts[0], fill=(0, 220, 0),
           stroke_width=2, stroke_fill=(0, 0, 0))
    d.text((10, H - 32), f"FPS {fps:.1f}", font=fonts[0], fill=(255, 255, 0))
    return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)


def save_report(run_dir, events, tracks, thr):
    with open(run_dir / "events.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["الوقت", "رقم الشخص", "الحركة", "الجنس", "احتمال امرأة"])
        for e in events:
            tr = tracks[e["tid"]]
            w.writerow([e["time"], e["tid"], "دخول" if e["dir"] == "in" else "خروج",
                        GENDER_AR[tr.gender(thr)], f"{tr.p_female:.2f}"])
    c = tally(events, tracks, thr)
    summary = {
        "دخل": {"المجموع": sum(c["in"].values()), "رجال": c["in"]["male"], "نساء": c["in"]["female"]},
        "خرج": {"المجموع": sum(c["out"].values()), "رجال": c["out"]["male"], "نساء": c["out"]["female"]},
        "الموجودين بالنهاية": max(0, sum(c["in"].values()) - sum(c["out"].values())),
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def parse_args():
    p = argparse.ArgumentParser(description="عداد حضور المؤتمر (دخول/خروج + رجال/نساء)")
    p.add_argument("--source", default="0", help="0 = كاميرا اللابتوب، أو مسار فيديو، أو رابط http/rtsp")
    p.add_argument("--line", default="0.0,0.5,1.0,0.5", help="خط الباب x1,y1,x2,y2 كنسبة من 0 إلى 1")
    p.add_argument("--pick-line", action="store_true", help="حدد خط الباب بالماوس")
    p.add_argument("--flip", action="store_true", help="اعكس اتجاه الدخول والخروج")
    p.add_argument("--model", default="yolo11m.pt", help="نموذج YOLO (n أسرع، m أدق، l أدق وأبطأ)")
    p.add_argument("--clip", default="ViT-L-14", help="نموذج CLIP (ViT-B-32 أسرع وأقل دقة)")
    p.add_argument("--clip-weights", default="datacomp_xl_s13b_b90k")
    p.add_argument("--conf", type=float, default=0.1, help="أقل ثقة للاكتشاف (المتتبع يفلتر بعدها)")
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--tracker", default=str(HERE / "tracker.yaml"))
    p.add_argument("--margin", type=int, default=10, help="هامش بالبكسل حول الخط ضد العد المكرر")
    p.add_argument("--cooldown", type=float, default=1.5, help="ثواني قبل ما ينعد نفس الشخص مرة ثانية")
    p.add_argument("--relink-sec", type=float, default=2.0, help="لو ضاع شخص ورجع خلال هالمدة نربطه بحالته")
    p.add_argument("--relink-dist", type=float, default=0.15, help="أقصى مسافة للربط (نسبة من عرض الصورة)")
    p.add_argument("--max-side", type=int, default=960, help="نصغّر الصورة لهالحجم قبل المعالجة (أسرع)")
    p.add_argument("--min-height", type=int, default=60, help="أصغر طول شخص بالبكسل نصنّفه")
    p.add_argument("--sample-every", type=int, default=3, help="نصنّف الشخص كل كم فريم")
    p.add_argument("--max-samples", type=int, default=10, help="أقصى عدد عينات لكل شخص")
    p.add_argument("--female-thr", type=float, default=0.5, help="لازم احتمال امرأة يوصل لهالحد وإلا = رجل")
    p.add_argument("--head-weight", type=float, default=0.6, help="وزن منطقة الرأس مقابل الجسم")
    p.add_argument("--save-video", default=None, help="احفظ الفيديو الناتج بهالمسار")
    p.add_argument("--save-crops", default=None, help="احفظ صور الأشخاص بمجلد (لتدريب نموذج خاص لاحقاً)")
    p.add_argument("--no-show", action="store_true", help="بدون نافذة عرض")
    p.add_argument("--out", default="runs", help="مجلد التقارير")
    return p.parse_args()


def main():
    a = parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[i] الجهاز: {dev}", flush=True)
    det = YOLO(a.model)
    clf = AsyncClassifier(GenderClassifier(dev, a.clip, a.clip_weights, a.head_weight))
    src = int(a.source) if a.source.isdigit() else a.source

    run_dir = Path(a.out) / datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir.mkdir(parents=True, exist_ok=True)
    crops_dir = Path(a.save_crops) if a.save_crops else None
    if crops_dir:
        crops_dir.mkdir(parents=True, exist_ok=True)

    tracks = {}   # رقم ثابت للشخص -> حالته
    alias = {}    # رقم المتتبع -> الرقم الثابت (لو المتتبع غيّر رقمه)
    events = []
    line, line_shape, writer, flip = None, None, None, a.flip
    fonts = (load_font(22), load_font(30))
    fps, t_prev, fi = 0.0, time.time(), 0
    counts, n_events = tally(events, tracks, a.female_thr), 0

    cam = Camera(src, a.max_side)
    print("[i] جاهز. q = خروج، f = عكس الاتجاه، r = تصفير", flush=True)
    try:
        while True:
            frame = cam.read()
            if frame is None:
                if cam.ended:
                    break
                if not a.no_show and (cv2.waitKey(30) & 0xFF) == ord("q"):
                    break
                continue
            fi += 1
            now = time.time()
            H, W = frame.shape[:2]
            r = det.track(frame, persist=True, classes=[0], conf=a.conf, imgsz=a.imgsz,
                          tracker=a.tracker, device=dev, verbose=False)[0]

            # ---------- خط الباب ----------
            if line is not None and line_shape != (H, W):
                line = None
            if line is None:
                line_shape = (H, W)
                pts = pick_line(frame) if a.pick_line else None
                if pts is None:
                    x1, y1, x2, y2 = map(float, a.line.split(","))
                    pts = [(int(x1 * W), int(y1 * H)), (int(x2 * W), int(y2 * H))]
                else:
                    a.line = f"{pts[0][0]/W:.3f},{pts[0][1]/H:.3f},{pts[1][0]/W:.3f},{pts[1][1]/H:.3f}"
                    a.pick_line = False
                    print(f'[i] للمرة الجاية استخدم: --line "{a.line}"', flush=True)
                line = Line(*pts)
                if not a.no_show:
                    cv2.namedWindow("Conference Counter", cv2.WINDOW_NORMAL)
                    scale = min(1.0, 850 / H, 1400 / W)
                    cv2.resizeWindow("Conference Counter", int(W * scale), int(H * scale))
                if a.save_video and writer is None:
                    writer = cv2.VideoWriter(a.save_video, cv2.VideoWriter_fourcc(*"mp4v"), 25, (W, H))

            # ---------- الاكتشافات ----------
            dets = []
            if r.boxes is not None and r.boxes.id is not None:
                xyxy = r.boxes.xyxy.cpu().numpy().astype(int)
                ids = r.boxes.id.cpu().numpy().astype(int)
                for (x1, y1, x2, y2), tid in zip(xyxy, ids):
                    x1, y1, x2, y2 = max(0, x1), max(0, y1), min(W - 1, x2), min(H - 1, y2)
                    if x2 > x1 and y2 > y1:
                        dets.append((int(tid), x1, y1, x2, y2))

            # الأرقام المعروفة أولاً، بعدين الجديدة نحاول نربطها بشخص ضاع قبل شوي
            active = {alias[t] for t, *_ in dets if t in alias}
            for tid, x1, y1, x2, y2 in dets:
                if tid in alias:
                    continue
                c = np.array([(x1 + x2) / 2, (y1 + y2) / 2])
                best, best_d = None, a.relink_dist * max(W, H)
                for cid, tr in tracks.items():
                    if cid in active or tr.pos is None or now - tr.last_seen > a.relink_sec:
                        continue
                    dd = float(np.linalg.norm(tr.pos - c))
                    if dd < best_d:
                        best, best_d = cid, dd
                cid = best if best is not None else tid
                while best is None and cid in tracks:  # رقم مستخدم قبل
                    cid += 100000
                alias[tid] = cid
                tracks.setdefault(cid, Track())
                active.add(cid)

            visible, done = [], set()
            for tid, x1, y1, x2, y2 in dets:
                cid = alias[tid]
                if cid in done:  # نفس الشخص طلع بمربعين، ناخذ الأول بس
                    continue
                done.add(cid)
                tr = tracks[cid]
                c = np.array([(x1 + x2) / 2, (y1 + y2) / 2])
                tr.pos, tr.last_seen = c, now

                # عد الدخول / الخروج
                s, on_segment = line.side(c, a.margin)
                if s != 0:
                    if (tr.side != 0 and s != tr.side and on_segment
                            and now - tr.last_cross >= a.cooldown):
                        direction = "in" if (s == 1) != flip else "out"
                        events.append({"time": datetime.now().isoformat(timespec="seconds"),
                                       "tid": cid, "dir": direction})
                        tr.last_cross = now
                    tr.side = s

                # عينة للتصنيف (تنرسل للخيط الثاني)
                if ((y2 - y1) >= a.min_height and tr.n + tr.pending < a.max_samples
                        and fi - tr.last_sample >= a.sample_every):
                    if clf.submit(cid, frame[y1:y2, x1:x2].copy()):
                        tr.pending += 1
                        tr.last_sample = fi
                visible.append((cid, x1, y1, x2, y2))

            for cid, p, crop in clf.results():
                tr = tracks[cid]
                tr.pending -= 1
                if p is None:
                    continue
                tr.p_sum += p
                tr.n += 1
                if crops_dir and tr.n in (1, 4, 7, 10):
                    cv2.imwrite(str(crops_dir / f"{run_dir.name}_{cid}_{tr.n}.jpg"), crop)

            if fi % 5 == 0 or len(events) != n_events:  # نحدّث الأرقام بدون ما نثقّل كل فريم
                counts = tally(events, tracks, a.female_thr)
                n_events = len(events)

            t = time.time()
            fps = 0.9 * fps + 0.1 * (1.0 / max(t - t_prev, 1e-6))
            t_prev = t

            out = draw(frame, line, visible, tracks, counts, flip, fonts, a.female_thr, fps)
            if writer:
                writer.write(out)
            if not a.no_show:
                cv2.imshow("Conference Counter", out)
                k = cv2.waitKey(1) & 0xFF
                if k == ord("q"):
                    break
                if k == ord("f"):
                    flip = not flip
                if k == ord("r"):
                    events.clear()
                    counts, n_events = tally(events, tracks, a.female_thr), 0
                    print("[i] تم تصفير العداد", flush=True)
    except KeyboardInterrupt:
        pass
    finally:
        cam.stop()
        if writer:
            writer.release()
        cv2.destroyAllWindows()
        summary = save_report(run_dir, events, tracks, a.female_thr)
        print("\n===== الملخص =====")
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        print(f"[i] التقرير محفوظ في: {run_dir.resolve()}", flush=True)


if __name__ == "__main__":
    main()
