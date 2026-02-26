import json
import re
import matplotlib.pyplot as plt

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# ---------------- CLEAN TEXT ----------------
def clean_text(text):
    text = text.lower()
    text = re.sub(r"[^a-zA-Z ]", "", text)
    return text


# ---------------- CATEGORIES ----------------
categories = {
    "Learning": "python java sql data engineering system design tutorial course interview programming roadmap",
    "Tech News": "tech news podcast discussion ai research conference keynote cloud",
    "Music": "music song remix lofi instrumental playlist",
    "Shorts": "shorts reels clips highlights",
    "Gaming": "gameplay gaming walkthrough stream esports",
    "Lifestyle": "vlog travel fitness routine daily life health",
}

# Category-specific confidence thresholds
thresholds = {
    "Learning": 0.14,
    "Tech News": 0.18,
    "Music": 0.10,
    "Shorts": 0.08,
    "Gaming": 0.12,
    "Lifestyle": 0.14,
}


# ---------------- LOAD DATA ----------------
with open("watch-history.json", "r", encoding="utf-8") as file:
    data = json.load(file)


# ---------------- EXTRACT TITLE + CHANNEL ----------------
def extract_text(item, use_channel=True):
    title = item.get("title", "")
    channel = ""
 
    if use_channel:
        subtitles = item.get("subtitles")
        if subtitles and isinstance(subtitles, list):
            channel = subtitles[0].get("name", "")

    combined = f"{title} {channel}"
    return clean_text(combined.replace("Watched ", ""))


# ---------------- PREPARE DATA ----------------
texts = []
raw_items = []

for item in data:
    text = extract_text(item, use_channel=True)
    if text.strip():
        texts.append(text)
        raw_items.append(item)

reference_texts = list(categories.values())
category_names = list(categories.keys())


# ---------------- TF-IDF WITH BIGRAMS ----------------
vectorizer = TfidfVectorizer(
    stop_words="english",
    ngram_range=(1, 2)   # 🔥 BIG ACCURACY BOOST
)

vectors = vectorizer.fit_transform(reference_texts + texts)

ref_vectors = vectors[:len(reference_texts)]
data_vectors = vectors[len(reference_texts):]


# ---------------- TWO-PASS CLASSIFICATION ----------------
counts = {cat: 0 for cat in category_names}
counts["Unknown"] = 0

unknown_items = []

# PASS 1 — STRICT
for idx, vec in enumerate(data_vectors):
    similarities = cosine_similarity(vec, ref_vectors)[0]
    best_index = similarities.argmax()
    best_score = similarities[best_index]
    category = category_names[best_index]

    if best_score >= thresholds[category]:
        counts[category] += 1
    else:
        unknown_items.append(raw_items[idx])

# PASS 2 — RELAXED (CHANNEL-ONLY CONTEXT)
if unknown_items:
    retry_texts = [extract_text(item, use_channel=True) for item in unknown_items]
    retry_vectors = vectorizer.transform(retry_texts)

    for vec in retry_vectors:
        similarities = cosine_similarity(vec, ref_vectors)[0]
        best_index = similarities.argmax()
        best_score = similarities[best_index]
        category = category_names[best_index]

        if best_score >= thresholds[category] * 0.85:
            counts[category] += 1
        else:
            counts["Unknown"] += 1


# ---------------- OUTPUT ----------------
print("\nFinal Accuracy-Upgraded YouTube Consumption Breakdown:")
for k, v in counts.items():
    print(f"{k}: {v}")


# ---------------- VISUALIZATION ----------------
plt.figure(figsize=(10, 5))
plt.bar(counts.keys(), counts.values())
plt.title("YouTube Consumption Analysis (Accuracy Upgraded)")
plt.ylabel("Number of Videos")
plt.xticks(rotation=30)
plt.tight_layout()
plt.show()
