"""
Generates SYNTHETIC Arabic restaurant-complaint data in the exact shape that
src/run_bakeoff.py expects, so the sequential benchmark can run when the real
data/processed files are not available.

Output (written next to the `src` folder):
    data/processed/train.csv        columns: text, label, category
    data/processed/val.csv          same columns
    data/processed/label_map.json   {category_name: label_id}

Usage (from the repo root):
    py make_synthetic_data.py            # 6000 train rows, 1000 val rows
    py make_synthetic_data.py 12000 1500 # custom sizes

Everything is seeded, so every team member who runs this gets IDENTICAL files.
These files are for timing/scalability measurements only (NOT model quality).
Document in the report that the benchmark data is synthetic.
"""
import json
import random
import sys
from pathlib import Path

import pandas as pd

SEED = 42
N_TRAIN = int(sys.argv[1]) if len(sys.argv) > 1 else 6000
N_VAL = int(sys.argv[2]) if len(sys.argv) > 2 else 1000

OUT = Path(__file__).resolve().parent / "data" / "processed"

# category -> (sampling weight, phrases). "جودة الطعام" is the dominant class,
# the same name run_bakeoff.py subsamples (DOMINANT_CATEGORY).
CATEGORIES = {
    "جودة الطعام": (0.45, [
        "الأكل كان بارد وطعمه سيء",
        "الطعام غير طازج ومالح كثير",
        "الوجبة وصلت ناقصة وطعمها مو زي كل مرة",
        "اللحم كان ني من الداخل",
        "الأكل ما يستاهل وطعمه ماسخ",
        "الدجاج ناشف وبدون نكهة",
        "الصلصة كانت فاسدة والخبز قديم",
    ]),
    "الخدمة": (0.10, [
        "الموظف كان أسلوبه سيء ولا اهتم فينا",
        "الخدمة بطيئة والجرسون ما رد علينا",
        "تعامل الموظفين غير محترم",
        "طلبنا الفاتورة أكثر من مرة وما جاء أحد",
        "الكاشير رد علينا بطريقة مزعجة",
    ]),
    "النظافة": (0.09, [
        "الطاولات كانت وسخة",
        "دورات المياه غير نظيفة وريحتها سيئة",
        "لقينا حشرات بالمكان",
        "الأواني ما كانت نظيفة",
        "المكان مو مرتب وفيه أوساخ",
    ]),
    "الأسعار": (0.09, [
        "الأسعار غالية مقارنة بالكمية",
        "الفاتورة طلعت أعلى من المتوقع",
        "ما يستاهل هالسعر أبداً",
        "تم احتساب رسوم إضافية بدون إبلاغنا",
        "العروض غير حقيقية والسعر مبالغ فيه",
    ]),
    "وقت الانتظار": (0.08, [
        "انتظرنا أكثر من ساعة قبل ما يجي الطلب",
        "الطلب تأخر كثير",
        "وقت التحضير طويل جداً",
        "وقفنا بالطابور وقت طويل",
        "التأخير كان مبالغ فيه",
    ]),
    "الأجواء": (0.07, [
        "المكان مزدحم وصوت الموسيقى عالي",
        "الجلسة غير مريحة والإضاءة سيئة",
        "التكييف ما كان يشتغل والجو حار",
        "الأجواء ما تناسب العوائل",
        "الضوضاء كانت مزعجة",
    ]),
    "التوصيل": (0.07, [
        "السائق تأخر والطلب وصل بارد",
        "التغليف كان سيء والأكل انسكب",
        "الطلب وصل غلط",
        "ما وصلني الطلب أبداً",
        "التوصيل تأخر وما رد السائق",
    ]),
    "الحجز": (0.05, [
        "حجزنا مسبقاً وما كان في طاولة جاهزة",
        "ألغوا الحجز بدون إشعار",
        "ما رد أحد على رقم الحجز",
        "تم تغيير موعد الحجز بدون إخبارنا",
        "الحجز ما انسجل بالنظام",
    ]),
}

OPENERS = ["", "", "والله", "للأسف", "بصراحة", "تجربتي كانت سيئة،", "زرت المطعم أمس و"]
CLOSERS = ["", "", "ما راح أكرر الزيارة", "أتمنى يتحسن الوضع", "أرجو معالجة الموضوع", "تقييمي ضعيف"]

NAMES = list(CATEGORIES)
LABEL_MAP = {name: i for i, name in enumerate(NAMES)}
WEIGHTS = [CATEGORIES[n][0] for n in NAMES]


def make_review(rng):
    cat = rng.choices(NAMES, weights=WEIGHTS, k=1)[0]
    phrases = rng.sample(CATEGORIES[cat][1], k=rng.choice([1, 2, 2, 3]))
    if rng.random() < 0.25:  # a little noise: mention another category too
        other = rng.choice([n for n in NAMES if n != cat])
        phrases.append(rng.choice(CATEGORIES[other][1]))
        rng.shuffle(phrases)
    parts = [rng.choice(OPENERS)] + phrases + [rng.choice(CLOSERS)]
    text = " و".join(p for p in parts[1:-1]) if len(parts) > 3 else parts[1]
    text = " ".join(x for x in [parts[0], text, parts[-1]] if x)
    return {"text": text, "label": LABEL_MAP[cat], "category": cat}


def build(n, seed):
    rng = random.Random(seed)
    return pd.DataFrame([make_review(rng) for _ in range(n)])


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    train = build(N_TRAIN, SEED)
    val = build(N_VAL, SEED + 1)
    train.to_csv(OUT / "train.csv", index=False, encoding="utf-8")
    val.to_csv(OUT / "val.csv", index=False, encoding="utf-8")
    with open(OUT / "label_map.json", "w", encoding="utf-8") as f:
        json.dump(LABEL_MAP, f, ensure_ascii=False, indent=2)
    print(f"train rows: {len(train)}  val rows: {len(val)}  labels: {len(LABEL_MAP)}")
    print(train["category"].value_counts())
    print("saved to", OUT)


if __name__ == "__main__":
    main()
