"""
Yemek Analizi – Tanıma, Porsiyon, Kalori ve Sağlık Önerisi
==========================================================

Notebook'ta eğitilen modelleri (MobileNetV2 ve SVM) ve porsiyon ölçümünü kullanan web arayüzü.

Sekmeler
--------
1. Yemek Analizi              : tanıma, porsiyon ölçümü, kalori kartı, sağlık önerisi, Grad-CAM, sesli anlatım
2. Görüntü İşleme Laboratuvarı: CLAHE, filtreler, kenar bulma, segmentasyon (canlı parametrelerle)
3. Modelin Gözünden           : MobileNetV2 ara katmanları ve SVM'nin kullandığı klasik özellikler
4. Model Performansı          : test seti sonuçları
5. Hakkında

Çalıştırmak için (proje klasöründe):
    python app.py
Tarayıcıda otomatik açılır:  http://127.0.0.1:7860
"""

import base64
import json
import os
import re
import time
import warnings
from pathlib import Path

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
warnings.filterwarnings("ignore", category=UserWarning)

import cv2
import gradio as gr
import joblib
import matplotlib
import numpy as np
import pandas as pd
import tensorflow as tf
from matplotlib.figure import Figure
from skimage.feature import hog, local_binary_pattern
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score,
                             classification_report, confusion_matrix)
from tensorflow import keras

tf.get_logger().setLevel("ERROR")

MUTED = "#8B9AB0"
matplotlib.rcParams.update({
    "figure.facecolor": "none", "axes.facecolor": "none", "savefig.facecolor": "none",
    "text.color": MUTED, "axes.labelcolor": MUTED, "axes.titlecolor": MUTED, "xtick.color": MUTED,
    "ytick.color": MUTED, "axes.edgecolor": "#3B4A66", "legend.frameon": False, "font.size": 10,
    "axes.spines.top": False, "axes.spines.right": False,
})
DL_COLOR, SVM_COLOR = "#14B8A6", "#60A5FA"

# =========================================================================== ayarlar
ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "models"
IMG_SIZE = 224
SEED = 42
UNSURE_THRESHOLD = 0.60          # bu güvenin altındaki tahminler "emin değilim" olarak işaretlenir
DAILY_KCAL = 2000                # ortalama bir yetişkinin günlük kalori ihtiyacı
WALK_KCAL_PER_MIN = 4            # tempolu yürüyüşte dakikada yakılan yaklaşık kalori

CLASSES = (MODEL_DIR / "labels.txt").read_text(encoding="utf-8").split()
NAMES = {"hamburger": "Hamburger", "pizza": "Pizza", "makarna": "Makarna",
         "mercimek": "Mercimek Çorbası", "salata": "Salata"}
EMOJI = {"hamburger": "🍔", "pizza": "🍕", "makarna": "🍝", "mercimek": "🥣", "salata": "🥗"}
FACTS = {
    "hamburger": "Adını Almanya'nın Hamburg şehrinden alır; adında \"ham\" geçse de içinde jambon yoktur.",
    "pizza": "Napoli usulü pizzacılık sanatı 2017'de UNESCO Somut Olmayan Kültürel Miras listesine alındı.",
    "makarna": "Al dente pişirilen makarna daha yavaş sindirildiği için daha uzun süre tok tutar.",
    "mercimek": "Kırmızı mercimek bitkisel protein ve lif bakımından zengindir; Türk mutfağının en sevilen çorbalarındandır.",
    "salata": "Salatanın kalorisinin büyük kısmı genellikle sostan gelir; zeytinyağını ölçülü kullanmak kaloriyi belirgin şekilde düşürür.",
}
NUTRITION = json.loads((MODEL_DIR / "nutrition.json").read_text(encoding="utf-8"))
HEALTH_STYLE = {"Sağlıksız": ("bad", "🔴"), "Dikkatli": ("warn", "🟡"), "Sağlıklı": ("ok", "🟢")}


def pretty(cls):
    return f"{EMOJI.get(cls, '🍽️')} {NAMES.get(cls, cls.title())}"


def name(cls):
    return NAMES.get(cls, cls.title())


# =========================================================================== modeller
print("Modeller yükleniyor...")
cnn = keras.models.load_model(MODEL_DIR / "food_cnn.keras", compile=False)
svm = joblib.load(MODEL_DIR / "svm.joblib")

base = next(layer for layer in cnn.layers if isinstance(layer, keras.Model))   # MobileNetV2
rescale = cnn.get_layer("rescale")
gap = cnn.get_layer("gap")
classifier = cnn.get_layer("classifier")

# Modelin gözünden: farklı derinlikteki katmanlar
INSIDE_LAYERS = [("Conv1_relu", "1. evrişim – kenarlar ve renk geçişleri"),
                 ("block_3_expand_relu", "Blok 3 – basit dokular"),
                 ("block_6_expand_relu", "Blok 6 – desenler"),
                 ("block_13_expand_relu", "Blok 13 – nesne parçaları"),
                 ("out_relu", "Son katman – yemeğe özgü özellikler")]
inside_model = keras.Model(base.input, [base.get_layer(n).output for n, _ in INSIDE_LAYERS])


def to_224(rgb):
    """CNN girdisi: notebook'taki gibi TensorFlow ile 224x224'e (float32, 0-255)."""
    return tf.image.resize(rgb, (IMG_SIZE, IMG_SIZE)).numpy().astype(np.float32)


def img_224(rgb):
    """Klasik yöntemler için: notebook'taki load_image gibi OpenCV ile 224x224 (uint8)."""
    return cv2.resize(rgb, (IMG_SIZE, IMG_SIZE))


def cnn_predict(rgb):
    return cnn(to_224(rgb)[None], training=False).numpy()[0]


def extract_features(img):
    """Notebook'taki SVM özellikleri: HSV renk histogramı + HOG + LBP (224x224 girdi)."""
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    color = cv2.calcHist([hsv], [0, 1, 2], None, [8, 8, 8], [0, 180, 0, 256, 0, 256]).ravel()
    color /= color.sum() + 1e-6
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    hog_feat = hog(cv2.resize(gray, (64, 64)), orientations=9, pixels_per_cell=(8, 8), cells_per_block=(2, 2))
    lbp = local_binary_pattern(gray, P=8, R=1, method="uniform")
    lbp_hist, _ = np.histogram(lbp, bins=10, range=(0, 10), density=True)
    return np.concatenate([color, hog_feat, lbp_hist])


def svm_predict(rgb):
    return str(svm.predict(extract_features(img_224(rgb))[None])[0])


def grad_cam(rgb):
    """Modelin karar verirken baktığı bölgeleri ısı haritası olarak döndürür."""
    x224 = to_224(rgb)
    x = tf.convert_to_tensor(x224[None])
    with tf.GradientTape() as tape:
        fmap = base(rescale(x), training=False)
        tape.watch(fmap)
        preds = classifier(gap(fmap))
        score = preds[:, int(tf.argmax(preds[0]))]
    grads = tape.gradient(score, fmap)[0]
    weights = tf.reduce_mean(grads, axis=(0, 1))
    cam = tf.nn.relu(tf.reduce_sum(fmap[0] * weights, axis=-1)).numpy()
    cam = cv2.resize(cam / (cam.max() + 1e-8), (IMG_SIZE, IMG_SIZE))
    heat = cv2.cvtColor(cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB)
    base_img = np.clip(x224, 0, 255).astype(np.uint8)
    return base_img, cv2.addWeighted(base_img, 0.6, heat, 0.4, 0)


def read_rgb(path):
    return cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)


def clean(image):
    """Gradio'dan gelen görseli 3 kanallı uint8 RGB'ye çevirir."""
    if image is None:
        return None
    img = np.asarray(image)
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    return np.ascontiguousarray(img[..., :3]).astype(np.uint8)


# =========================================================================== porsiyon ölçümü (notebook 4.5)
def detect_plate(img):
    """Tabağı veya kâseyi görseldeki en belirgin büyük çember olarak arar (Hough dönüşümü)."""
    gray = cv2.medianBlur(cv2.cvtColor(img, cv2.COLOR_RGB2GRAY), 5)
    w = gray.shape[1]
    circles = cv2.HoughCircles(gray, cv2.HOUGH_GRADIENT, dp=1.2, minDist=w, param1=100, param2=35,
                               minRadius=int(0.25 * w), maxRadius=int(0.55 * w))
    if circles is None:
        return None
    x, y, r = circles[0, 0]
    return int(x), int(y), int(r)


def circle_mask(shape, plate):
    m = np.zeros(shape[:2], np.uint8)
    cv2.circle(m, plate[:2], plate[2], 255, -1)
    return m


def rim_on_food(food, plate):
    """Çemberin biraz dışındaki halkanın ne kadarının yemeğin üstüne düştüğü."""
    ring = np.zeros_like(food)
    cv2.circle(ring, plate[:2], int(plate[2] * 1.08), 255, 3)
    return np.count_nonzero(ring & food) / max(np.count_nonzero(ring), 1)


def segment_food(img):
    """Doygunluk + Otsu ile başlatılan GrabCut, ardından morfoloji ve delik doldurma."""
    h, w = img.shape[:2]
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    sat = cv2.GaussianBlur(hsv[..., 1], (5, 5), 0)
    t, _ = cv2.threshold(sat, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    gc = np.where((sat > t) & (hsv[..., 2] > 50), cv2.GC_PR_FGD, cv2.GC_PR_BGD).astype(np.uint8)
    m = int(0.05 * w)
    gc[:m, :] = cv2.GC_BGD
    gc[-m:, :] = cv2.GC_BGD
    gc[:, :m] = cv2.GC_BGD
    gc[:, -m:] = cv2.GC_BGD
    if not np.any(gc == cv2.GC_PR_FGD):
        return np.zeros((h, w), np.uint8)

    cv2.setRNGSeed(SEED)
    bgd_model, fgd_model = np.zeros((1, 65)), np.zeros((1, 65))
    cv2.grabCut(img, gc, None, bgd_model, fgd_model, 5, cv2.GC_INIT_WITH_MASK)
    mask = np.where((gc == cv2.GC_FGD) | (gc == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)

    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(mask)
    for c in contours:
        if cv2.contourArea(c) >= 0.03 * h * w:
            cv2.drawContours(filled, [c], -1, 255, -1)
    return filled


def analyze_portion(img):
    food = segment_food(img)
    plate = detect_plate(img)
    if plate is not None and np.count_nonzero(food) > 0:
        pm = circle_mask(img.shape, plate)
        inside = np.count_nonzero(food & pm) / np.count_nonzero(food)
        if inside < 0.85 or np.count_nonzero(pm) < np.count_nonzero(food) or rim_on_food(food, plate) > 0.5:
            plate = None
    if plate is not None:
        region = circle_mask(img.shape, plate)
        food = food & region
    else:
        region = np.full(img.shape[:2], 255, np.uint8)
    ratio = np.count_nonzero(food) / np.count_nonzero(region)
    return plate, food, ratio


def estimate_calories(label, ratio, plate_found):
    info = NUTRITION[label]
    factor = float(np.clip(ratio / info["ref_ratio"], 0.5, 1.5)) if plate_found else 1.0
    grams = info["portion_g"] * factor
    kcal = grams * info["kcal_100g"] / 100
    if not plate_found:
        size = "Standart"
    elif factor < 0.85:
        size = "Küçük"
    elif factor > 1.15:
        size = "Büyük"
    else:
        size = "Normal"
    return grams, kcal, size


def portion_overlay(img, plate, mask):
    """Yemek bölgesini teal renkle boyar, tabağı ve yemeğin konturunu çizer."""
    out = img.copy()
    tint = np.zeros_like(out)
    tint[:] = (20, 184, 166)
    sel = mask > 0
    out[sel] = cv2.addWeighted(out, 0.45, tint, 0.55, 0)[sel]
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(out, contours, -1, (255, 255, 255), 2, cv2.LINE_AA)
    if plate is not None:
        cv2.circle(out, plate[:2], plate[2], (250, 204, 21), 2, cv2.LINE_AA)
    return out


# =========================================================================== test seti
def to_path(p):
    return ROOT / str(p).replace("\\", "/")


split = pd.read_csv(ROOT / "split.csv") if (ROOT / "split.csv").exists() else None
PERF = None
EXAMPLES = []
if split is not None:
    print("Test seti değerlendiriliyor...")
    test = split[split["split"] == "test"]
    imgs = [read_rgb(to_path(p)) for p in test["path"]]
    y_true = test["label"].to_numpy()
    # Notebook'taki gibi görseller TensorFlow ile okunur; böylece sonuçlar notebook'la birebir aynı çıkar
    tf_imgs = [tf.image.resize(tf.image.decode_jpeg(tf.io.read_file(str(to_path(p))), channels=3),
                               (IMG_SIZE, IMG_SIZE)).numpy() for p in test["path"]]
    cnn_p = np.array(CLASSES)[cnn.predict(np.stack(tf_imgs), verbose=0).argmax(axis=1)]
    svm_p = svm.predict(np.stack([extract_features(img_224(im)) for im in imgs]))
    PERF = {"y": y_true, "cnn": cnn_p, "svm": svm_p,
            "cnn_acc": accuracy_score(y_true, cnn_p), "svm_acc": accuracy_score(y_true, svm_p),
            "n_images": len(split), "n_test": len(test)}
    for c in CLASSES:
        rows = test[test["label"] == c]
        EXAMPLES += [[str(to_path(p))] for p in rows["path"].head(2)]


# =========================================================================== fotoğraf kalite kontrolü
def quality_check(rgb):
    """Klasik görüntü işleme ölçümleriyle fotoğrafın kalitesini değerlendirir."""
    h, w = rgb.shape[:2]
    scale = 512 / max(h, w)
    small = cv2.resize(rgb, (int(w * scale), int(h * scale))) if scale < 1 else rgb
    gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)
    sharp = cv2.Laplacian(gray, cv2.CV_64F).var()          # netlik: Laplacian varyansı
    bright = float(gray.mean())                             # parlaklık: ortalama gri değer
    contrast = float(gray.std())                            # kontrast: standart sapma
    checks = [
        ("Netlik", f"{sharp:.0f}", "ok" if sharp >= 120 else "warn" if sharp >= 40 else "bad",
         "Net" if sharp >= 120 else "Biraz bulanık" if sharp >= 40 else "Bulanık"),
        ("Parlaklık", f"{bright:.0f}", "ok" if 60 <= bright <= 200 else "warn" if 35 <= bright <= 225 else "bad",
         "Uygun" if 60 <= bright <= 200 else ("Karanlık" if bright < 60 else "Çok parlak")),
        ("Kontrast", f"{contrast:.0f}", "ok" if contrast >= 40 else "warn" if contrast >= 20 else "bad",
         "Uygun" if contrast >= 40 else "Düşük"),
        ("Çözünürlük", f"{w}×{h}", "ok" if min(h, w) >= 224 else "warn",
         "Yeterli" if min(h, w) >= 224 else "Düşük"),
    ]
    tips = []
    if checks[0][2] != "ok":
        tips.append("Fotoğraf bulanık görünüyor, telefonu sabit tutarak daha net çekin.")
    if checks[1][2] != "ok":
        tips.append("Işık yetersiz, daha aydınlık bir ortamda çekin." if bright < 60
                    else "Fotoğraf çok parlak, doğrudan ışıktan kaçının.")
    if checks[2][2] != "ok":
        tips.append("Kontrast düşük; yemeği arka plandan ayıracak bir açı deneyin.")
    return checks, tips


def quality_html(checks, tips):
    items = "".join(f"<div class='q-item {s}'><div class='q-name'>{n}</div><div class='q-val'>{v}</div>"
                    f"<div class='q-state'>{st}</div></div>" for n, v, s, st in checks)
    tip_block = (f"<ul class='q-tips'>{''.join(f'<li>{t}</li>' for t in tips)}</ul>" if tips else
                 "<div class='q-good'>✔ Fotoğraf kalitesi analiz için uygun.</div>")
    return (f"<div class='card fade-up'><div class='card-title'>📸 Fotoğraf kalite kontrolü</div>"
            f"<div class='q-grid'>{items}</div>{tip_block}</div>")


# =========================================================================== 1. sekme: yemek analizi
EMPTY_RESULT = """
<div class='card empty fade-up'>
  <div class='empty-icon'>🍽️</div>
  <div class='empty-title'>Bir yemek fotoğrafı yükleyin</div>
  <div class='empty-sub'>Fotoğraf yükleyin, kameranızla çekin ya da soldaki örneklerden birini seçin.
  Yemek tanınır, porsiyonu ölçülür, kalorisi hesaplanır ve sağlık önerisi verilir.</div>
</div>"""


def ring(p, unsure=False):
    a, b = ("#F59E0B", "#FBBF24") if unsure else ("#10B981", "#22D3EE")
    return (f"<div class='ring' style='background: conic-gradient(from 0deg, {a}, {b} {p * 3.6:.0f}deg, "
            f"var(--ring-track) {p * 3.6:.0f}deg);'><div class='ring-inner'>%{p:.0f}</div></div>")


def prob_bars(probs, title="Sınıf olasılıkları"):
    order = np.argsort(probs)[::-1]
    rows = "".join(
        f"<div class='bar-row{' top' if i == 0 else ''}'><span class='bar-name'>{pretty(CLASSES[j])}</span>"
        f"<div class='bar-track'><div class='bar-fill' style='width:{max(probs[j] * 100, 0.8):.1f}%'></div></div>"
        f"<span class='bar-val'>%{probs[j] * 100:.1f}</span></div>"
        for i, j in enumerate(order))
    return f"<div class='card fade-up'><div class='card-title'>{title}</div><div class='bars'>{rows}</div></div>"


def nutrition_html(cls, grams, kcal, size, ratio, plate_found):
    info = NUTRITION[cls]
    daily = kcal / DAILY_KCAL * 100
    walk = kcal / WALK_KCAL_PER_MIN
    css, dot = HEALTH_STYLE[info["health"]]
    portion_note = (f"Tabak bulundu · yemek tabağın %{ratio * 100:.0f}'ini kaplıyor" if plate_found else
                    "Tabak bulunamadı · standart porsiyon kabul edildi")
    alt = info["alternative"]
    alt_block = (f"<div class='alt'><div class='alt-label'>🥗 Sağlıklı alternatif</div><div>{alt}</div></div>"
                 if "Zaten" not in alt else
                 "<div class='alt good'><div class='alt-label'>✨ Harika seçim</div><div>Bu yemek zaten sağlıklı bir tercih.</div></div>")
    return f"""
    <div class='nut-grid fade-up'>
      <div class='card kcal'>
        <div class='card-title'>🔥 Kalori tahmini</div>
        <div class='kcal-main'><span class='kcal-num'>{kcal:.0f}</span><span class='kcal-unit'>kcal</span></div>
        <div class='kcal-sub'>{size} porsiyon · yaklaşık {grams:.0f} g</div>
        <div class='daily'>
          <div class='daily-top'><span>Günlük ihtiyacın</span><b>%{daily:.0f}</b></div>
          <div class='bar-track'><div class='bar-fill daily-fill' style='width:{min(daily, 100):.0f}%'></div></div>
          <div class='daily-note'>{DAILY_KCAL} kcal'lik günlük ihtiyaca göre</div>
        </div>
        <div class='mini-grid'>
          <div class='mini'><div class='mini-val'>🚶 {walk:.0f} dk</div><div class='mini-lbl'>yakmak için tempolu yürüyüş</div></div>
          <div class='mini'><div class='mini-val'>{info['kcal_100g']} kcal</div><div class='mini-lbl'>100 gramda</div></div>
        </div>
        <div class='note'>📐 {portion_note}</div>
      </div>
      <div class='card health'>
        <div class='card-title'>❤️ Sağlık değerlendirmesi</div>
        <span class='badge {css}'>{dot} {info['health']}</span>
        <p class='advice'>{info['advice']}</p>
        {alt_block}
        <div class='fact'>💡 <b>Biliyor muydunuz?</b> {FACTS.get(cls, '')}</div>
      </div>
    </div>"""


def speech_text(cls, conf, unsure, svm_cls, grams, kcal, size):
    if unsure:
        return ("Bu yemeği tanıyamadım. Fotoğraf tanıdığım beş yemekten biri gibi görünmüyor. "
                "Tabağın tamamının göründüğü, iyi ışıkta çekilmiş bir yemek fotoğrafı deneyin.")
    info = NUTRITION[cls]
    alt = re.sub(r"\(~(\d+) kcal\)", r", yaklaşık \1 kalori", info["alternative"])
    text = (f"Bu bir {name(cls)}. Yüzde {conf:.0f} güvenle tahmin ediyorum. "
            f"{size} porsiyon, yaklaşık {grams:.0f} gram ve {kcal:.0f} kalori; "
            f"günlük ihtiyacının yüzde {kcal / DAILY_KCAL * 100:.0f}'i. "
            f"Sağlık değerlendirmesi: {info['health']}. {info['advice']} ")
    if "Zaten" not in info["alternative"]:
        text += f"Sağlıklı alternatif: {alt}."
    else:
        text += "Bu yemek zaten sağlıklı bir seçim."
    return text


def analyze(image, history):
    image = clean(image)
    if image is None:
        return EMPTY_RESULT, "", None, None, "", "", "", history, history_gallery(history)

    t0 = time.perf_counter()
    probs = cnn_predict(image)
    t_cnn = (time.perf_counter() - t0) * 1000
    svm_cls = svm_predict(image)
    base_img, cam = grad_cam(image)

    order = probs.argsort()[::-1]
    c_idx = int(order[0])
    conf = float(probs[c_idx]) * 100
    margin = float(probs[order[0]] - probs[order[1]])
    cls = CLASSES[c_idx]
    unsure = (probs[c_idx] < UNSURE_THRESHOLD or margin < 0.25
              or (svm_cls != cls and probs[c_idx] < 0.98))

    small = img_224(image)
    plate, mask, ratio = analyze_portion(small)
    grams, kcal, size = estimate_calories(cls, ratio, plate is not None)
    overlay = portion_overlay(small, plate, mask)

    warn = ""
    if unsure:
        warn = ("<div class='alert warn'>🤔 <b>Bu fotoğrafta tanıdığım bir yemek bulamadım.</b> "
                "Tanıdığım yemekler: hamburger, pizza, makarna, mercimek çorbası ve salata. "
                "Tabağın tamamının göründüğü, iyi ışıkta çekilmiş bir yemek fotoğrafı deneyin."
                f"<br><span style='opacity:.75'>En yakın tahminler: {pretty(CLASSES[order[0]])} "
                f"%{probs[order[0]] * 100:.0f} · {pretty(CLASSES[order[1]])} "
                f"%{probs[order[1]] * 100:.0f}</span></div>")
    agree = ("<span class='pill ok'>✔ İki model aynı fikirde</span>" if cls == svm_cls
             else "<span class='pill warn'>⚠ Modeller farklı tahmin etti</span>")
    css, dot = HEALTH_STYLE[NUTRITION[cls]["health"]]
    chips = "" if unsure else (f"<div class='chips'><span class='chip'>🔥 {kcal:.0f} kcal</span>"
                               f"<span class='chip'>⚖️ {grams:.0f} g · {size.lower()}</span>"
                               f"<span class='chip {css}'>{dot} {NUTRITION[cls]['health']}</span></div>")
    versus = "" if unsure else f"""
      <div class='versus'>
        <div class='vs-card dl'><div class='vs-model'>🧠 Derin öğrenme · MobileNetV2</div>
          <div class='vs-pred'>{pretty(cls)}</div><div class='vs-meta'>%{conf:.1f} güven · {t_cnn:.0f} ms</div></div>
        <div class='vs-card svm'><div class='vs-model'>📐 Klasik yöntem · SVM</div>
          <div class='vs-pred'>{pretty(svm_cls)}</div><div class='vs-meta'>renk + HOG + LBP özellikleri</div></div>
      </div>
      {agree}"""
    title_label = "Sonuç" if unsure else "Tanınan yemek"
    title_name = "🤔 Yemek tanınamadı" if unsure else pretty(cls)
    result = f"""
    <div class='card result fade-up'>
      <div class='result-top'>
        {ring(conf, unsure)}
        <div>
          <div class='result-label'>{title_label}</div>
          <div class='result-name'>{title_name}</div>
          {chips}
        </div>
      </div>
      {warn}
      {versus}
    </div>"""

    nut = "" if unsure else nutrition_html(cls, grams, kcal, size, ratio, plate is not None)
    checks, tips = quality_check(image)
    speech = speech_text(cls, conf, unsure, svm_cls, grams, kcal, size)

    thumb = cv2.resize(image, (120, 120))
    _, buf = cv2.imencode(".jpg", cv2.cvtColor(thumb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 80])
    b64 = base64.b64encode(buf).decode()
    history = list(history or [])
    if not history or history[0][0] != b64:
        history = ([(b64, "🤔 Tanınamadı" if unsure else pretty(cls), "?" if unsure else f"{kcal:.0f} kcal")]
                   + history)[:10]
    return (result, nut, overlay, (base_img, cam), prob_bars(probs, "Sınıf olasılıkları · MobileNetV2"),
            quality_html(checks, tips), speech, history, history_gallery(history))


def history_gallery(history):
    if not history:
        return ""
    items = "".join(f"<div class='h-item'><img src='data:image/jpeg;base64,{b64}'/>"
                    f"<div class='h-name'>{nm}</div><div class='h-conf'>{kc}</div></div>"
                    for b64, nm, kc in history)
    return f"<div class='card fade-up'><div class='card-title'>🕘 Son analizler</div><div class='h-strip'>{items}</div></div>"


SPEAK_JS = """
(text, auto) => {
  if (auto === false || !text) { return; }
  const s = window.speechSynthesis;
  if (!s) { return; }
  s.cancel();
  const u = new SpeechSynthesisUtterance(text);
  u.lang = 'tr-TR';
  u.rate = 1.0;
  const pick = () => {
    const voices = s.getVoices();
    const v = voices.find(v => (v.lang || '').toLowerCase().startsWith('tr') && /natural|online/i.test(v.name))
           || voices.find(v => (v.lang || '').toLowerCase().startsWith('tr'));
    if (v) { u.voice = v; }
    s.speak(u);
  };
  if (s.getVoices().length) { pick(); } else { s.onvoiceschanged = () => { s.onvoiceschanged = null; pick(); }; }
}
"""
SPEAK_NOW_JS = SPEAK_JS.replace("(text, auto) =>", "(text) => { const auto = true;", 1).rstrip() + "\n}"
STOP_JS = "() => { if (window.speechSynthesis) { window.speechSynthesis.cancel(); } }"
THEME_JS = """
() => {
  const dark = !document.body.classList.contains('dark');
  document.body.classList.toggle('dark', dark);
  document.querySelector('gradio-app')?.classList.toggle('dark', dark);
}
"""


# =========================================================================== 2. sekme: görüntü işleme laboratuvarı
def kmeans_segment(img, k):
    pixels = img.reshape(-1, 3).astype(np.float32)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0)
    _, labels, centers = cv2.kmeans(pixels, k, None, criteria, 3, cv2.KMEANS_PP_CENTERS)
    return centers.astype(np.uint8)[labels.ravel()].reshape(img.shape)


def histogram_figure(img):
    fig = Figure(figsize=(9, 3), dpi=100)
    ax1, ax2 = fig.subplots(1, 2)
    for i, (col, nm) in enumerate(zip(["#F43F5E", "#10B981", "#3B82F6"], ["R", "G", "B"])):
        ax1.plot(cv2.calcHist([img], [i], None, [256], [0, 256]).ravel(), color=col, label=nm, linewidth=1.2)
    ax1.set_title("RGB histogramı")
    ax1.set_xlim(0, 255)
    ax1.legend()
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    mask = ((hsv[..., 1] > 60) & (hsv[..., 2] > 40)).astype(np.uint8)
    h = cv2.calcHist([hsv], [0], mask, [36], [0, 180]).ravel()
    h = h / (h.sum() + 1e-6)
    centers = np.arange(36) * 10 + 5
    colors = [cv2.cvtColor(np.uint8([[[c // 2, 220, 230]]]), cv2.COLOR_HSV2RGB)[0, 0] / 255 for c in centers]
    ax2.bar(centers, h, width=9, color=colors)
    ax2.set_title("Ton (hue) dağılımı")
    ax2.set_xlabel("ton (derece)")
    ax2.set_xlim(0, 360)
    fig.tight_layout()
    return fig


def process_lab(image, clahe_clip, median_k, canny_low, canny_high, k):
    image = clean(image)
    if image is None:
        return [], None, None
    img = cv2.resize(image, (IMG_SIZE * 2, IMG_SIZE * 2), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)

    lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
    lab[..., 0] = cv2.createCLAHE(clipLimit=float(clahe_clip), tileGridSize=(8, 8)).apply(lab[..., 0])
    clahe = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
    median = cv2.medianBlur(img, int(median_k))
    bilateral = cv2.bilateralFilter(img, 9, 75, 75)
    sharpen = cv2.filter2D(img, -1, np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]]))
    canny = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 0), int(canny_low), int(canny_high))
    mag = np.hypot(cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3), cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3))
    sobel = np.uint8(255 * mag / (mag.max() + 1e-8))
    sat = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)[..., 1]
    t, otsu = cv2.threshold(cv2.GaussianBlur(sat, (5, 5), 0), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    kmeans = kmeans_segment(cv2.resize(img, (IMG_SIZE, IMG_SIZE)), int(k))

    small = img_224(image)
    plate, mask, ratio = analyze_portion(small)
    plate_vis = small.copy()
    if plate is not None:
        cv2.circle(plate_vis, plate[:2], plate[2], (250, 204, 21), 2, cv2.LINE_AA)

    gallery = [(img, "Orijinal"), (clahe, f"CLAHE ({clahe_clip})"),
               (median, f"Median {int(median_k)}×{int(median_k)}"), (bilateral, "Bilateral filtre"),
               (sharpen, "Keskinleştirme"), (sobel, "Sobel"), (canny, f"Canny ({int(canny_low)}/{int(canny_high)})"),
               (kmeans, f"K-means (k={int(k)})"), (otsu, f"Otsu (t={t:.0f})"),
               (plate_vis, "Hough: tabak " + ("var" if plate is not None else "yok")),
               (mask, "GrabCut maskesi"), (portion_overlay(small, plate, mask), f"Porsiyon: %{ratio * 100:.0f}")]
    return gallery, (img, clahe), histogram_figure(img)


# =========================================================================== 3. sekme: modelin gözünden
def channel_tile(fmap, k=6):
    """Bir katmandaki en çok aktive olan k kanalı renkli küçük resimler olarak döndürür."""
    strongest = np.argsort(fmap.mean(axis=(0, 1)))[::-1][:k]
    tiles = []
    cmap = matplotlib.colormaps["viridis"]
    for ch in strongest:
        m = fmap[..., ch]
        m = (m - m.min()) / (m.max() - m.min() + 1e-8)
        tiles.append(cmap(cv2.resize(m, (96, 96), interpolation=cv2.INTER_NEAREST))[..., :3])
    return tiles


def inside_cnn(image):
    image = clean(image)
    if image is None:
        return None, None, None
    x224 = to_224(image)
    outs = [o.numpy()[0] for o in inside_model(rescale(x224[None]), training=False)]
    base_img, cam = grad_cam(image)
    probs = cnn_predict(image)
    c = int(probs.argmax())

    pipeline = [(base_img, "1. Girdi (224×224)")]
    for (lname, desc), fmap in zip(INSIDE_LAYERS, outs):
        mean = fmap.mean(axis=-1)
        mean = (mean - mean.min()) / (mean.max() - mean.min() + 1e-8)
        heat = (matplotlib.colormaps["viridis"](cv2.resize(mean, (224, 224)))[..., :3] * 255).astype(np.uint8)
        pipeline.append((heat, f"{len(pipeline) + 1}. {desc.split(' – ')[0]} ({fmap.shape[0]}×{fmap.shape[1]}×{fmap.shape[2]})"))
    pipeline.append((cam, f"{len(pipeline) + 1}. Grad-CAM → {pretty(CLASSES[c])} %{probs[c] * 100:.0f}"))

    fig = Figure(figsize=(10, 9), dpi=100)
    axes = fig.subplots(len(INSIDE_LAYERS), 6)
    for row, ((lname, desc), fmap) in enumerate(zip(INSIDE_LAYERS, outs)):
        for col, tile in enumerate(channel_tile(fmap)):
            axes[row, col].imshow(tile)
            axes[row, col].set_xticks([])
            axes[row, col].set_yticks([])
        axes[row, 0].set_ylabel(f"{desc.split(' – ')[0]}\n{fmap.shape[0]}×{fmap.shape[1]}", fontsize=9)
        axes[row, 2].set_title(desc, fontsize=10, loc="left")
    fig.suptitle("Her katmanda en çok aktive olan 6 kanal (özellik haritası)", fontsize=12)
    fig.tight_layout()
    return pipeline, fig, classic_features_figure(image)


def classic_features_figure(image):
    rgb = img_224(image)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    _, hog_img = hog(cv2.resize(gray, (64, 64)), orientations=9, pixels_per_cell=(8, 8),
                     cells_per_block=(2, 2), visualize=True)
    lbp = local_binary_pattern(gray, P=8, R=1, method="uniform")
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)

    fig = Figure(figsize=(12, 3.2), dpi=100)
    axes = fig.subplots(1, 4)
    axes[0].imshow(rgb)
    axes[0].set_title("Girdi (224×224)")
    axes[1].imshow(hog_img, cmap="gray")
    axes[1].set_title("HOG – şekil / kenar yönleri")
    axes[2].imshow(lbp, cmap="gray")
    axes[2].set_title("LBP – doku")
    for ax in axes[:3]:
        ax.axis("off")
    h = cv2.calcHist([hsv], [0], None, [18], [0, 180]).ravel()
    h /= h.sum() + 1e-6
    centers = np.arange(18) * 20 + 10
    colors = [cv2.cvtColor(np.uint8([[[c // 2, 220, 230]]]), cv2.COLOR_HSV2RGB)[0, 0] / 255 for c in centers]
    axes[3].bar(centers, h, width=18, color=colors)
    axes[3].set_title("Renk – ton histogramı")
    axes[3].set_xlabel("ton (derece)")
    fig.tight_layout()
    return fig


# =========================================================================== 4. sekme: performans
def confusion_figure(y, pred, title, cmap):
    fig = Figure(figsize=(5, 4.6), dpi=100)
    ax = fig.subplots()
    ConfusionMatrixDisplay(confusion_matrix(y, pred, labels=CLASSES),
                           display_labels=[name(c).split()[0] for c in CLASSES]).plot(
        ax=ax, cmap=cmap, colorbar=False, xticks_rotation=45)
    ax.set_title(title)
    ax.set_xlabel("Tahmin")
    ax.set_ylabel("Gerçek")
    fig.tight_layout()
    return fig


def class_table():
    reports = {nm: classification_report(PERF["y"], pred, labels=CLASSES, output_dict=True, zero_division=0)
               for nm, pred in (("MobileNetV2", PERF["cnn"]), ("SVM", PERF["svm"]))}
    rows = []
    for c in CLASSES:
        row = [pretty(c)]
        for nm in ("MobileNetV2", "SVM"):
            r = reports[nm][c]
            row.append(f"{r['precision']:.2f} / {r['recall']:.2f} / {r['f1-score']:.2f}")
        rows.append(row)
    return pd.DataFrame(rows, columns=["Yemek", "MobileNetV2 (kesinlik / duyarlılık / F1)",
                                       "SVM (kesinlik / duyarlılık / F1)"])


def nutrition_table():
    rows = [[pretty(c), f"{v['portion_g']} g", f"{v['kcal_100g']} kcal",
             f"{v['portion_g'] * v['kcal_100g'] / 100:.0f} kcal", v["health"]] for c, v in NUTRITION.items()]
    return pd.DataFrame(rows, columns=["Yemek", "Standart porsiyon", "100 g'da", "Porsiyon kalorisi", "Sağlık"])


def dataset_table():
    t = pd.crosstab(split["label"], split["split"]).reindex(index=CLASSES,
                                                             columns=["eğitim", "doğrulama", "test"]).fillna(0).astype(int)
    t["toplam"] = t.sum(axis=1)
    t.index = [pretty(c) for c in t.index]
    t = t.reset_index()
    t.columns = ["Yemek", "Eğitim", "Doğrulama", "Test", "Toplam"]
    return t


# =========================================================================== görünüm
CSS = """
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Plus+Jakarta+Sans:wght@500;600;700;800&display=swap');

:root {
  --ya-emerald: #10B981; --ya-teal: #14B8A6; --ya-cyan: #22D3EE; --ya-mint: #6EE7B7;
  --ya-text-soft: #64748B; --ring-track: rgba(100,116,139,.18);
  --ya-card: #FFFFFF; --ya-line: #E2E8F0; --ya-glow: 0 1px 2px rgba(15,23,42,.04), 0 12px 32px -18px rgba(15,23,42,.18);
}
.dark {
  --ya-text-soft: #94A3B8; --ring-track: rgba(148,163,184,.14);
  --ya-card: #0F1B2D; --ya-line: #1C2B42; --ya-glow: 0 1px 0 rgba(255,255,255,.03) inset, 0 18px 40px -24px rgba(0,0,0,.8);
}

.gradio-container {max-width: 1280px !important; margin: auto !important;
                   font-family: 'Inter', 'Segoe UI', system-ui, sans-serif !important;}
.gradio-container h1, .gradio-container h2, .gradio-container h3, .gradio-container h4,
.card-title, .result-name, .vs-pred, .metric .value, .brand, .stat b, .bar-name, .empty-title, .kcal-num {
  font-family: 'Plus Jakarta Sans', 'Inter', 'Segoe UI', sans-serif !important; letter-spacing: -.015em;}
footer {display: none !important;}

/* ---------------- üst bant ---------------- */
#hero {position: relative; overflow: hidden; border-radius: 24px; padding: 30px 34px 26px 34px; color: #fff;
       background:
         radial-gradient(620px 280px at 90% -15%, rgba(34,211,238,.40), transparent 60%),
         radial-gradient(560px 280px at -5% 125%, rgba(16,185,129,.50), transparent 60%),
         linear-gradient(135deg, #07111F 0%, #0B1C2E 55%, #0A2A2A 100%);
       border: 1px solid rgba(255,255,255,.08); box-shadow: 0 24px 60px -30px rgba(16,185,129,.55);}
#hero::before {content: ""; position: absolute; inset: 0; opacity: .35; pointer-events: none;
       background-image: linear-gradient(rgba(255,255,255,.05) 1px, transparent 1px),
                         linear-gradient(90deg, rgba(255,255,255,.05) 1px, transparent 1px);
       background-size: 28px 28px; mask-image: linear-gradient(180deg, #000 0%, transparent 85%);}
.hero-top {position: relative; display: flex; align-items: center; gap: 18px;}
.logo {width: 58px; height: 58px; flex: none; filter: drop-shadow(0 10px 22px rgba(16,185,129,.55));}
.brand {font-size: .8rem; font-weight: 700; letter-spacing: .2em; text-transform: uppercase;
        background: linear-gradient(90deg, #6EE7B7, #67E8F9); -webkit-background-clip: text; color: transparent;}
#hero h1 {margin: 2px 0 0 0; font-size: 2.1rem; font-weight: 800; color: #fff; line-height: 1.15;}
#hero p {margin: 6px 0 0 0; color: #A7F3D0; font-size: 1rem; opacity: .9;}
.stats {position: relative; display: flex; flex-wrap: wrap; gap: 10px; margin-top: 22px;}
.stat {background: rgba(255,255,255,.06); border: 1px solid rgba(255,255,255,.12); backdrop-filter: blur(8px);
       border-radius: 14px; padding: 10px 16px; min-width: 150px;}
.stat b {display: block; font-size: 1.3rem; font-weight: 800; color: #fff;}
.stat span {font-size: .8rem; color: #99F6E4;}

#toolbar {justify-content: flex-end; margin: 8px 0 -4px 0;}
#toolbar button {max-width: 110px;}
.tab-nav button, button[role="tab"] {font-weight: 600 !important; font-size: .95rem !important;}

/* ---------------- kartlar ---------------- */
.card {border: 1px solid var(--ya-line); border-radius: 18px; padding: 20px; background: var(--ya-card);
       box-shadow: var(--ya-glow);}
.card + .card {margin-top: 12px;}
.card-title {font-weight: 700; font-size: 1rem; margin-bottom: 12px;}
.section-note {color: var(--ya-text-soft); margin: 4px 0 10px 0;}
.fade-up {animation: fadeUp .45s cubic-bezier(.2,.8,.2,1) both;}
@keyframes fadeUp {from {opacity: 0; transform: translateY(10px);} to {opacity: 1; transform: none;}}

.empty {text-align: center; padding: 50px 26px; border-style: dashed;}
.empty-icon {font-size: 2.6rem;}
.empty-title {font-weight: 700; font-size: 1.15rem; margin-top: 8px;}
.empty-sub {color: var(--ya-text-soft); margin: 6px auto 0 auto; font-size: .93rem; max-width: 460px; line-height: 1.55;}

/* ---------------- sonuç ---------------- */
.result {position: relative; overflow: hidden;}
.result::before {content: ""; position: absolute; inset: 0 0 auto 0; height: 3px;
                 background: linear-gradient(90deg, var(--ya-emerald), var(--ya-cyan));}
.result-top {display: flex; align-items: center; gap: 22px;}
.ring {width: 112px; height: 112px; border-radius: 50%; display: grid; place-items: center; flex: none;
       animation: pop .6s cubic-bezier(.2,1.4,.4,1) both;}
.ring-inner {width: 88px; height: 88px; border-radius: 50%; background: var(--ya-card); display: grid;
             place-items: center; font-weight: 800; font-size: 1.35rem; font-family: 'Plus Jakarta Sans', sans-serif;}
@keyframes pop {from {transform: scale(.7); opacity: 0;} to {transform: scale(1); opacity: 1;}}
.result-label {text-transform: uppercase; letter-spacing: .12em; font-size: .72rem; font-weight: 700;
               color: var(--ya-text-soft);}
.result-name {font-size: 2.3rem; font-weight: 800; line-height: 1.1; margin: 2px 0 8px 0;}
.chips {display: flex; flex-wrap: wrap; gap: 8px;}
.chip {border-radius: 999px; padding: 4px 12px; font-size: .84rem; font-weight: 600;
       background: rgba(20,184,166,.1); border: 1px solid rgba(20,184,166,.3);}
.chip.bad {background: rgba(244,63,94,.1); border-color: rgba(244,63,94,.35); color: #F43F5E;}
.chip.warn {background: rgba(245,158,11,.1); border-color: rgba(245,158,11,.4); color: #D97706;}
.chip.ok {background: rgba(16,185,129,.12); border-color: rgba(16,185,129,.4); color: #10B981;}
.versus {display: grid; grid-template-columns: 1fr 1fr; gap: 12px; margin: 18px 0 12px 0;}
.vs-card {border-radius: 14px; padding: 12px 14px; border: 1px solid var(--ya-line);}
.vs-card.dl {background: rgba(20,184,166,.08); border-color: rgba(20,184,166,.35);}
.vs-card.svm {background: rgba(96,165,250,.07); border-color: rgba(96,165,250,.35);}
.vs-model {font-size: .78rem; font-weight: 600; color: var(--ya-text-soft);}
.vs-pred {font-size: 1.15rem; font-weight: 700; margin: 3px 0;}
.vs-meta {font-size: .8rem; color: var(--ya-text-soft);}
.pill {display: inline-block; border-radius: 999px; padding: 4px 12px; font-weight: 600; font-size: .82rem;}
.pill.ok {background: rgba(16,185,129,.14); color: #10B981;}
.pill.warn {background: rgba(245,158,11,.16); color: #D97706;}
.alert {border-radius: 12px; padding: 10px 14px; margin-top: 14px; font-size: .92rem; line-height: 1.5;}
.alert.warn {background: rgba(245,158,11,.1); border: 1px solid rgba(245,158,11,.35);}

/* ---------------- kalori ve sağlık ---------------- */
.nut-grid {display: grid; grid-template-columns: 1fr 1fr; gap: 12px; margin-top: 12px;}
.nut-grid .card + .card {margin-top: 0;}
.kcal-main {display: flex; align-items: baseline; gap: 8px;}
.kcal-num {font-size: 3rem; font-weight: 800; line-height: 1; color: #14B8A6;}
.kcal-unit {font-size: 1.1rem; font-weight: 700; color: var(--ya-text-soft);}
.kcal-sub {color: var(--ya-text-soft); font-size: .9rem; margin-top: 4px;}
.daily {margin: 16px 0 12px 0;}
.daily-top {display: flex; justify-content: space-between; font-size: .88rem; margin-bottom: 6px;}
.daily-fill {background: linear-gradient(90deg, var(--ya-emerald), var(--ya-cyan)) !important;}
.daily-note {font-size: .74rem; color: var(--ya-text-soft); margin-top: 5px;}
.mini-grid {display: grid; grid-template-columns: 1fr 1fr; gap: 10px;}
.mini {border: 1px solid var(--ya-line); border-radius: 12px; padding: 10px 12px;}
.mini-val {font-weight: 700; font-size: 1.02rem;}
.mini-lbl {font-size: .74rem; color: var(--ya-text-soft); margin-top: 2px;}
.note {font-size: .8rem; color: var(--ya-text-soft); margin-top: 12px;}
.badge {display: inline-block; border-radius: 999px; padding: 6px 14px; font-weight: 700; font-size: .92rem;}
.badge.bad {background: rgba(244,63,94,.12); color: #F43F5E; border: 1px solid rgba(244,63,94,.35);}
.badge.warn {background: rgba(245,158,11,.12); color: #D97706; border: 1px solid rgba(245,158,11,.4);}
.badge.ok {background: rgba(16,185,129,.12); color: #10B981; border: 1px solid rgba(16,185,129,.4);}
.advice {line-height: 1.6; margin: 12px 0; font-size: .93rem;}
.alt {border-radius: 12px; padding: 12px 14px; font-size: .9rem; margin-bottom: 10px;
      background: rgba(20,184,166,.08); border: 1px solid rgba(20,184,166,.3);}
.alt.good {background: rgba(16,185,129,.08); border-color: rgba(16,185,129,.3);}
.alt-label {font-weight: 700; font-size: .78rem; text-transform: uppercase; letter-spacing: .06em;
            color: var(--ya-teal); margin-bottom: 4px;}
.fact {border-radius: 12px; padding: 12px 14px; font-size: .86rem; line-height: 1.5;
       border: 1px dashed var(--ya-line); color: var(--ya-text-soft);}

/* ---------------- olasılık çubukları ---------------- */
.bars {display: flex; flex-direction: column; gap: 10px;}
.bar-row {display: grid; grid-template-columns: 170px 1fr 62px; align-items: center; gap: 12px;}
.bar-name {font-weight: 600; font-size: .92rem;}
.bar-track {height: 10px; border-radius: 999px; background: var(--ring-track); overflow: hidden;}
.bar-fill {height: 100%; border-radius: 999px; background: rgba(148,163,184,.55);
           animation: grow .8s cubic-bezier(.2,.8,.2,1) both;}
.bar-row.top .bar-fill {background: linear-gradient(90deg, var(--ya-emerald), var(--ya-cyan));
                        box-shadow: 0 0 14px rgba(20,184,166,.45);}
.bar-val {text-align: right; font-variant-numeric: tabular-nums; font-size: .88rem; color: var(--ya-text-soft);}
.bar-row.top .bar-val {font-weight: 700; color: inherit;}
@keyframes grow {from {width: 0;}}

/* ---------------- kalite kontrolü ---------------- */
.q-grid {display: grid; grid-template-columns: repeat(4, 1fr); gap: 10px;}
.q-item {border-radius: 12px; padding: 10px 12px; border: 1px solid var(--ya-line);}
.q-item.ok {border-color: rgba(16,185,129,.4);} .q-item.warn {border-color: rgba(245,158,11,.45);}
.q-item.bad {border-color: rgba(244,63,94,.45);}
.q-name {font-size: .72rem; font-weight: 600; color: var(--ya-text-soft); text-transform: uppercase; letter-spacing: .06em;}
.q-val {font-size: 1.15rem; font-weight: 800; font-family: 'Plus Jakarta Sans', sans-serif; margin-top: 2px;}
.q-state {font-weight: 600; font-size: .84rem;}
.q-item.ok .q-state {color: #10B981;} .q-item.warn .q-state {color: #D97706;} .q-item.bad .q-state {color: #F43F5E;}
.q-tips {margin: 12px 0 0 18px; font-size: .9rem;}
.q-good {margin-top: 12px; color: #10B981; font-weight: 600; font-size: .9rem;}

/* ---------------- performans ---------------- */
.metric {border-radius: 18px; padding: 22px; text-align: center; border: 1px solid var(--ya-line);
         background: var(--ya-card); box-shadow: var(--ya-glow);}
.metric .value {font-size: 2.4rem; font-weight: 800;}
.metric .label {color: var(--ya-text-soft); font-size: .9rem;}
.metric.teal .value {background: linear-gradient(90deg, #10B981, #22D3EE); -webkit-background-clip: text; color: transparent;}
.metric.blue .value {color: #60A5FA;}
.metric.mint .value {color: #10B981;}
#speak-row button {min-width: 0;}
.h-strip {display: grid; grid-template-columns: repeat(5, 1fr); gap: 10px;}
.h-item {text-align: center;}
.h-item img {width: 100%; aspect-ratio: 1; object-fit: cover; border-radius: 12px; border: 1px solid var(--ya-line);}
.h-name {font-size: .76rem; font-weight: 600; margin-top: 4px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis;}
.h-conf {font-size: .72rem; color: var(--ya-text-soft);}
table, table * , .table-wrap * {font-family: 'Inter', 'Segoe UI', sans-serif !important;}
@media (max-width: 900px) {.nut-grid, .versus {grid-template-columns: 1fr;} .q-grid {grid-template-columns: repeat(2, 1fr);}}
"""

LOGO = """
<svg class='logo' viewBox='0 0 64 64' xmlns='http://www.w3.org/2000/svg'>
  <defs><linearGradient id='yag' x1='0' y1='0' x2='1' y2='1'>
    <stop offset='0' stop-color='#10B981'/><stop offset='1' stop-color='#22D3EE'/></linearGradient></defs>
  <rect x='2' y='2' width='60' height='60' rx='16' fill='url(#yag)'/>
  <circle cx='32' cy='34' r='17' fill='none' stroke='#fff' stroke-width='3'/>
  <circle cx='32' cy='34' r='10' fill='none' stroke='#fff' stroke-width='2' opacity='.6'/>
  <path d='M32 26c5-7 13-8 16-7-1 4-4 11-13 12' fill='#fff' opacity='.95'/>
  <path d='M14 14v6M50 14v6M14 14h6M50 14h-6' stroke='#fff' stroke-width='2.5' stroke-linecap='round' opacity='.7'/>
</svg>"""


def hero_html():
    stats = [(f"{len(CLASSES)}", "yemek türü")]
    if PERF:
        stats = [(f"%{PERF['cnn_acc'] * 100:.1f}", "MobileNetV2 doğruluğu"),
                 (f"%{PERF['svm_acc'] * 100:.1f}", "SVM doğruluğu"),
                 (f"{PERF['n_images']}", "görsel")] + stats
    stat_html = "".join(f"<div class='stat'><b>{v}</b><span>{k}</span></div>" for v, k in stats)
    return f"""
    <div id='hero'>
      <div class='hero-top'>{LOGO}
        <div><div class='brand'>Food Nutrition Analysis</div>
          <h1>Yemek Analizi</h1>
          <p>Tanıma · Porsiyon · Kalori · Sağlık Önerisi</p></div>
      </div>
      <div class='stats'>{stat_html}</div>
    </div>"""


ABOUT = """
## Proje hakkında

Bu uygulama, **Görüntü İşleme** dersi kapsamında geliştirilen yemek analizi projesinin arayüzüdür.
Bir yemek fotoğrafını 5 türden birine ayırır (**hamburger, pizza, makarna, mercimek çorbası, salata**),
tabağı referans alarak porsiyonu ölçer, kaloriyi tahmin eder ve sağlık önerisi verir.

### Veri seti
- Pexels, Unsplash ve Google'dan toplanan, her yemekten yaklaşık 40 görsel (toplam 196)
- dHash ile kopya ayıklama, en uzun kenarı 512 piksele küçültme
- Katmanlı bölme: %70 eğitim, %15 doğrulama, %15 test

### Yöntemler
| Aşama | Kullanılan teknikler |
|---|---|
| Ön işleme | Renk uzayları (HSV, LAB), histogram eşitleme, CLAHE |
| Filtreleme | Gauss, medyan, bilateral, keskinleştirme (PSNR ile karşılaştırma) |
| Kenar bulma | Sobel, Canny |
| Tabak tespiti | Hough çember dönüşümü ve çember doğrulama |
| Yemek segmentasyonu | Doygunluk + Otsu ile başlatılan GrabCut, morfolojik açma/kapama, kontur doldurma |
| Kalori tahmini | Porsiyon oranı → gram → kalori; günlük ihtiyaç ve yürüyüş karşılığı |
| Klasik sınıflandırma | HSV renk histogramı + HOG + LBP, RBF çekirdekli SVM |
| Derin öğrenme | MobileNetV2 ile transfer öğrenme ve ince ayar, veri çoğaltma |
| Açıklanabilirlik | Grad-CAM, ara katman özellik haritaları |
| Kalite kontrolü | Laplacian varyansı (netlik), ortalama parlaklık, kontrast |

### Sınırlılıklar
- Kalori değerleri **yaklaşıktır** ve tıbbi tavsiye yerine geçmez.
- Hough dönüşümü yalnızca tam çemberleri bulur; eğik çekilmiş fotoğraflarda tabak elips göründüğü için
  bulunamaz ve standart porsiyon kullanılır.
- Model yalnızca bu 5 yemeği tanır; başka bir yemek verildiğinde "emin değilim" uyarısı her zaman çıkmayabilir.
- Yemeğe bitişik küçük nesneler (sos kâsesi, ekmek) maskeye karışabilir.

### Kullanılan teknolojiler
Python · OpenCV · scikit-image · scikit-learn · TensorFlow / Keras · Gradio
"""

THEME = gr.themes.Soft(
    primary_hue="emerald", secondary_hue="teal", neutral_hue="slate", radius_size="lg", text_size="md",
    font=[gr.themes.GoogleFont("Inter"), "Segoe UI", "system-ui", "sans-serif"],
    font_mono=[gr.themes.GoogleFont("JetBrains Mono"), "Consolas", "monospace"],
).set(
    body_background_fill="#F4F7F8", body_background_fill_dark="#08111F",
    block_background_fill="#FFFFFF", block_background_fill_dark="#0F1B2D",
    border_color_primary="#E2E8F0", border_color_primary_dark="#1C2B42",
    block_border_color="#E2E8F0", block_border_color_dark="#1C2B42",
    button_primary_background_fill="linear-gradient(90deg, #10B981, #14B8A6)",
    button_primary_background_fill_dark="linear-gradient(90deg, #10B981, #14B8A6)",
    button_primary_background_fill_hover="linear-gradient(90deg, #059669, #0D9488)",
    button_primary_background_fill_hover_dark="linear-gradient(90deg, #059669, #0D9488)",
    button_primary_text_color="#FFFFFF", button_primary_text_color_dark="#FFFFFF",
    block_title_text_weight="600", block_label_text_weight="600",
)

DARK_ON_LOAD_JS = """
() => {
  document.body.classList.add('dark');
  document.querySelector('gradio-app')?.classList.add('dark');
}
"""


def build_demo():
    with gr.Blocks(title="Yemek Analizi · Tanıma, Porsiyon, Kalori", analytics_enabled=False) as demo:
        gr.HTML(hero_html())
        with gr.Row(elem_id="toolbar"):
            theme_btn = gr.Button("🌓 Tema", size="sm", variant="secondary", scale=0)
        theme_btn.click(None, js=THEME_JS)

        with gr.Tabs():
            # ================= 1. yemek analizi
            with gr.Tab("🍽️ Yemek Analizi"):
                history = gr.State([])
                with gr.Row(equal_height=False):
                    with gr.Column(scale=5):
                        img_in = gr.Image(label="Yemek fotoğrafı", type="numpy", height=340,
                                          sources=["upload", "webcam", "clipboard"])
                        with gr.Row():
                            clear_btn = gr.Button("Temizle", variant="secondary")
                            run_btn = gr.Button("🔍 Analiz Et", variant="primary")
                        with gr.Row(elem_id="speak-row"):
                            auto_speak = gr.Checkbox(value=True, label="🔊 Sonucu otomatik seslendir", scale=3)
                            speak_btn = gr.Button("▶ Dinle", size="sm", scale=1)
                            stop_btn = gr.Button("⏹ Durdur", size="sm", scale=1)
                        if EXAMPLES:
                            gr.Examples(EXAMPLES, inputs=img_in, label="Örnek test görselleri", examples_per_page=10)
                        quality_out = gr.HTML()
                        history_out = gr.HTML()
                    with gr.Column(scale=7):
                        result_html = gr.HTML(EMPTY_RESULT)
                        nutrition_out = gr.HTML()
                        with gr.Row(equal_height=True):
                            portion_out = gr.Image(label="Porsiyon ölçümü",
                                                   height=300, interactive=False)
                            cam_out = gr.ImageSlider(label="Grad-CAM (kaydırın)", height=300)
                        label_out = gr.HTML()
                speech_box = gr.Textbox(visible=False)

                outputs = [result_html, nutrition_out, portion_out, cam_out, label_out, quality_out,
                           speech_box, history, history_out]
                for trigger in (run_btn.click, img_in.change):
                    trigger(analyze, [img_in, history], outputs).then(None, [speech_box, auto_speak], js=SPEAK_JS)
                speak_btn.click(None, [speech_box], js=SPEAK_NOW_JS)
                stop_btn.click(None, js=STOP_JS)
                clear_btn.click(lambda h: (None, EMPTY_RESULT, "", None, None, "", "", "", h, history_gallery(h)),
                                [history], [img_in] + outputs, js=STOP_JS)

            # ================= 2. görüntü işleme laboratuvarı
            with gr.Tab("🔬 Görüntü İşleme Laboratuvarı"):
                gr.Markdown("Bir fotoğraf yükleyin ve parametreleri değiştirin; notebook'taki adımlar **anında** "
                            "uygulanır. Son üç kare, porsiyon ölçümünün adımlarıdır.", elem_classes="section-note")
                with gr.Row(equal_height=False):
                    with gr.Column(scale=4):
                        lab_in = gr.Image(label="Fotoğraf", type="numpy", height=260,
                                          sources=["upload", "webcam", "clipboard"])
                        clahe_s = gr.Slider(1.0, 6.0, value=2.0, step=0.5, label="CLAHE kontrast sınırı")
                        median_s = gr.Slider(3, 15, value=5, step=2, label="Medyan filtre boyutu")
                        low_s = gr.Slider(0, 255, value=80, step=5, label="Canny alt eşik")
                        high_s = gr.Slider(0, 255, value=160, step=5, label="Canny üst eşik")
                        k_s = gr.Slider(2, 8, value=4, step=1, label="K-means renk sayısı (k)")
                        if EXAMPLES:
                            gr.Examples(EXAMPLES, inputs=lab_in, label="Örnekler", examples_per_page=10)
                    with gr.Column(scale=7):
                        gallery = gr.Gallery(label="Uygulanan teknikler", columns=4, height=620, object_fit="contain")
                        clahe_cmp = gr.ImageSlider(label="Önce / sonra: orijinal ↔ CLAHE", height=320)
                hist_plot = gr.Plot(show_label=False)
                lab_inputs = [lab_in, clahe_s, median_s, low_s, high_s, k_s]
                lab_in.change(process_lab, lab_inputs, [gallery, clahe_cmp, hist_plot])
                for s in lab_inputs[1:]:
                    s.release(process_lab, lab_inputs, [gallery, clahe_cmp, hist_plot])

            # ================= 3. modelin gözünden
            with gr.Tab("🧠 Modelin Gözünden"):
                gr.Markdown("MobileNetV2 bir fotoğrafı katman katman işler: ilk katmanlar **kenar ve renk geçişlerini**, "
                            "orta katmanlar **dokuları**, son katmanlar **yemeğe özgü parçaları** yakalar. "
                            "Altta, klasik yöntemin (SVM) kullandığı elle tasarlanmış özellikler yer alır.",
                            elem_classes="section-note")
                with gr.Row(equal_height=False):
                    with gr.Column(scale=3):
                        inside_in = gr.Image(label="Fotoğraf", type="numpy", height=260,
                                             sources=["upload", "webcam", "clipboard"])
                        inside_btn = gr.Button("🧠 Katmanları göster", variant="primary")
                        if EXAMPLES:
                            gr.Examples(EXAMPLES, inputs=inside_in, label="Örnekler", examples_per_page=10)
                    with gr.Column(scale=8):
                        pipeline_out = gr.Gallery(label="İşlem hattı: girdi → katmanlar → Grad-CAM", columns=7,
                                                  height=210, object_fit="contain")
                        maps_out = gr.Plot(show_label=False)
                gr.Markdown("#### 📐 Klasik yöntemin gördükleri (SVM'nin kullandığı özellikler)")
                classic_out = gr.Plot(show_label=False)
                for trigger in (inside_btn.click, inside_in.change):
                    trigger(inside_cnn, inside_in, [pipeline_out, maps_out, classic_out])

            # ================= 4. performans
            with gr.Tab("📊 Model Performansı"):
                if PERF:
                    gr.Markdown(f"Sonuçlar, modellerin eğitimde **hiç görmediği {PERF['n_test']} test görseli** "
                                "üzerinde hesaplanmıştır.", elem_classes="section-note")
                    with gr.Row():
                        gr.HTML(f"<div class='metric teal'><div class='value'>%{PERF['cnn_acc'] * 100:.1f}</div>"
                                "<div class='label'>🧠 MobileNetV2 (transfer öğrenme)</div></div>")
                        gr.HTML(f"<div class='metric blue'><div class='value'>%{PERF['svm_acc'] * 100:.1f}</div>"
                                "<div class='label'>📐 SVM (renk + HOG + LBP)</div></div>")
                        gr.HTML(f"<div class='metric mint'><div class='value'>"
                                f"{(PERF['cnn_acc'] - PERF['svm_acc']) * 100:+.1f}</div>"
                                "<div class='label'>derin öğrenmenin farkı (puan)</div></div>")
                    with gr.Row():
                        gr.Plot(confusion_figure(PERF["y"], PERF["cnn"], "MobileNetV2 – karışıklık matrisi", "GnBu"),
                                show_label=False)
                        gr.Plot(confusion_figure(PERF["y"], PERF["svm"], "SVM – karışıklık matrisi", "Blues"),
                                show_label=False)
                    gr.Dataframe(class_table(), label="Yemek bazında sonuçlar", interactive=False)
                    with gr.Row():
                        gr.Dataframe(dataset_table(), label="Veri seti dağılımı", interactive=False)
                        gr.Dataframe(nutrition_table(), label="Kalori referans tablosu", interactive=False)
                else:
                    gr.Markdown("`split.csv` bulunamadı. Önce notebook'u çalıştırın.")

            # ================= 5. hakkında
            with gr.Tab("ℹ️ Hakkında"):
                gr.Markdown(ABOUT)

    return demo


if __name__ == "__main__":
    build_demo().launch(server_name="127.0.0.1", server_port=7860, inbrowser=True,
                        theme=THEME, css=CSS, js=DARK_ON_LOAD_JS)
