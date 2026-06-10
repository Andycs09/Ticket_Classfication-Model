import re
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.metrics import silhouette_score, pairwise_distances
from sklearn.feature_extraction.text import CountVectorizer, ENGLISH_STOP_WORDS
import umap
import hdbscan

# =====================================================
# LOAD DATA
# =====================================================

df = pd.read_csv("a.csv")

# =====================================================
# CLEAN TEXT
# =====================================================

def clean_text(text):
    text = str(text).lower()

    text = re.sub(
        r"i\s*m\s*having\s*an\s*issue\s*with\s*the\s*product\s*purchased\s*please\s*assist",
        " ", text
    )

    TEMPLATE_PATTERNS = [
        r"i\s*ve\s*checked.*?software updates[^.]*",
        r"i\s*ve\s*performed.*?factory reset[^.]*",
        r"i\s*ve\s*tried.*?troubleshooting[^.]*",
        r"i\s*ve\s*contacted.*?customer support[^.]*",
        r"i\s*ve\s*reviewed.*?official support website[^.]*",
        r"i\s*ve\s*performed.*?reset[^.]*",
        r"hoping it would resolve the problem[^.]*",
        r"but it didn\s*t help[^.]*",
    ]
    for pattern in TEMPLATE_PATTERNS:
        text = re.sub(pattern, " ", text)

    text = re.sub(r"http\S+", " ", text)
    text = re.sub(r"\d+", " ", text)
    text = re.sub(r"[^a-zA-Z\s]", " ", text)
    text = re.sub(r"\s+", " ", text)

    return text.strip()

df["Ticket_clean"] = df["Ticket Description"].apply(clean_text)

# =====================================================
# ISSUE EXTRACTION
# =====================================================

ISSUE_KEYWORDS = [
    "password", "login", "account", "locked",
    "network", "wifi", "connect", "internet",
    "firmware", "update", "software", "install",
    "battery", "charging", "charger", "drain",
    "screen", "display", "flicker", "crack",
    "error", "crash", "freeze", "bug", "reboot",
    "deleted", "recover", "lost", "missing", "backup",
    "turning on", "won", "doesn", "unable", "cannot"
]

def extract_issue(text):
    sentences = re.split(r'[.!?\n]', text)
    matched = []
    for sentence in sentences:
        sentence = sentence.strip()
        if not sentence:
            continue
        if any(keyword in sentence for keyword in ISSUE_KEYWORDS):
            matched.append(sentence)
    return " ".join(matched) if matched else text

df["Issue_Only"] = df["Ticket_clean"].apply(extract_issue)

# =====================================================
# DEDUP
# =====================================================

def dedup_text(text):
    words = text.split()
    half  = len(words) // 2
    if half > 0 and words[:half] == words[half:half * 2]:
        return " ".join(words[:half])
    return text

df["Issue_Only"] = df["Issue_Only"].apply(dedup_text)

# =====================================================
# STOPWORDS — shared by BOTH embedding AND TF keyword extraction
# =====================================================

BOILERPLATE_WORDS = {
    "issue", "product", "purchased", "please", "assist",
    "problem", "customer", "ticket", "user", "help", "support",
    "having", "facing", "using", "used",
    "unable", "cannot", "cant", "didnt", "doesnt", "wont",
    "also", "still", "even", "however", "though", "although",
    "really", "actually", "basically", "just", "like", "need",
    "want", "make", "get", "got", "getting", "going", "work",
    "working", "works", "ve", "re", "ll", "don", "isn", "aren",
    "account", "device", "unit", "system", "service",
    "thing", "time", "way", "day", "week", "month",
    "tried", "try", "check", "checked", "fix", "fixed",
    "resolve", "resolved", "contact", "contacted",
    "restart", "restarted", "reset",
    "new", "old", "good", "bad", "same", "different",
    "start", "started", "stop", "stopped",
}

clustering_stopwords = set(ENGLISH_STOP_WORDS) | BOILERPLATE_WORDS

def remove_stopwords(text):
    return " ".join(w for w in text.split() if w not in clustering_stopwords)

df["Issue_For_Embedding"] = df["Issue_Only"].apply(remove_stopwords)
df["Issue_For_TF"]        = df["Issue_For_Embedding"]

# =====================================================
# EMBEDDINGS
# Encode once, save immediately — never recompute again.
# =====================================================

print("\nLoading BGE Model...")
model = SentenceTransformer("BAAI/bge-base-en-v1.5")

print("Generating Embeddings...")
X = model.encode(df["Issue_For_Embedding"].tolist(), show_progress_bar=True)
print("Embedding Shape:", X.shape)

# ── Save raw embeddings to disk ───────────────────────────────────
np.save("ticket_embeddings.npy", X)
print("Embeddings saved → ticket_embeddings.npy")

# =====================================================
# UMAP
# =====================================================

print("\nRunning UMAP...")
reducer = umap.UMAP(
  n_neighbors=15,
n_components=20,
metric="cosine",
random_state=42
)
X_umap = reducer.fit_transform(X)
print("UMAP Shape:", X_umap.shape)

# =====================================================
# HDBSCAN
# =====================================================

print("\nRunning HDBSCAN...")
clusterer = hdbscan.HDBSCAN(
#    min_cluster_size=8,
# min_samples=2,
# metric="euclidean",
# cluster_selection_method="leaf",
# prediction_data=True
min_cluster_size=20,
min_samples=5,
metric="euclidean"
)
labels = clusterer.fit_predict(X_umap)
df["cluster"] = labels
print(f"Clusters Found : {len(set(labels)) - (1 if -1 in labels else 0)}")
print(f"Noise Points   : {(labels == -1).sum()}")

# =====================================================
# HELPER: get unique tickets (deduplicate by content)
# =====================================================

def get_unique_tickets(docs, top_n=5):
    seen   = set()
    unique = []
    for doc in docs:
        key = doc.strip()[:150]
        if key not in seen:
            seen.add(key)
            unique.append(doc)
        if len(unique) >= top_n:
            break
    return unique

# =====================================================
# PHASE 2: CENTROID-BASED KEYWORD EXTRACTION
# =====================================================

TOP_K_CENTRAL = 100

cluster_summary  = []
cluster_labels   = {}
cluster_details  = {}

cluster_sizes = (
    df[df["cluster"] != -1]
    .groupby("cluster")
    .size()
    .sort_values(ascending=False)
)

SEP_WIDE   = "=" * 90
SEP_NARROW = "-" * 60

print("\n")
print(SEP_WIDE)
print("CLUSTER KEYWORD EXTRACTION — Centroid → Closest Tickets → TF (stopwords-cleaned)")
print(SEP_WIDE)

for cluster_id, cluster_size in cluster_sizes.items():

    cluster_idx          = df[df["cluster"] == cluster_id].index.tolist()
    cluster_embs         = X[cluster_idx]
    cluster_docs_display = df.loc[cluster_idx, "Issue_Only"].tolist()
    cluster_docs_tf      = df.loc[cluster_idx, "Issue_For_TF"].tolist()

    centroid  = cluster_embs.mean(axis=0, keepdims=True)
    distances = pairwise_distances(centroid, cluster_embs, metric="cosine")[0]

    k          = min(TOP_K_CENTRAL, len(cluster_docs_display))
    top_k_idx  = np.argsort(distances)[:k]
    dist_range = (distances[top_k_idx].min(), distances[top_k_idx].max())

    central_docs_tf = [cluster_docs_tf[i] for i in top_k_idx]
    vectorizer = CountVectorizer(
        stop_words=list(ENGLISH_STOP_WORDS),
        ngram_range=(1, 2),
        max_features=1000,
        min_df=2,
    )

    try:
        X_tf      = vectorizer.fit_transform(central_docs_tf)
        terms     = vectorizer.get_feature_names_out()
        scores    = X_tf.sum(axis=0).A1
        top_words = sorted(zip(terms, scores), key=lambda x: x[1], reverse=True)[:10]
    except ValueError:
        top_words = [("(no terms)", 0)]

    top_word                   = top_words[0][0]
    cluster_labels[cluster_id] = top_word

    central_docs_display = [cluster_docs_display[i] for i in top_k_idx]
    display_tickets      = get_unique_tickets(central_docs_display, top_n=5)

    print(f"\n{SEP_WIDE}")
    print(f"Cluster : {cluster_id}  |  Tickets: {cluster_size}  |  Label: {top_word}")
    print(SEP_WIDE)
    print("  Top Keywords : " + " | ".join(f"{w}({int(s)})" for w, s in top_words))
    print(f"  (centroid distance range: {dist_range[0]:.3f} – {dist_range[1]:.3f})")
    print("\n  Most Central Tickets (unique, up to 5):")
    for idx, ticket in enumerate(display_tickets, start=1):
        print(f"    {idx}. {ticket}")
        print("    " + SEP_NARROW)

    cluster_details[cluster_id] = {
        "size"    : cluster_size,
        "label"   : top_word,
        "keywords": top_words,
        "tickets" : display_tickets,
        "dist"    : dist_range,
    }

    cluster_summary.append({
        "cluster"      : cluster_id,
        "ticket_count" : cluster_size,
        "top_word"     : top_word,
        "tf_keywords"  : ", ".join(w for w, _ in top_words)
    })

# =====================================================
# AUTO LABEL (keyword-based — intermediate step)
# =====================================================

df["cluster_label"] = df["cluster"].map(cluster_labels)
df.loc[df["cluster"] == -1, "cluster_label"] = "noise"

# =====================================================
# MANUAL LABELS
# Replace auto keyword labels with meaningful business categories.
# Keys are HDBSCAN cluster IDs; values are your human-readable labels.
# =====================================================

MANUAL_LABELS = {
    # ── Software ───────────────────────────────────────────
    23: "Software Issue",
     4: "Software Issue",
    11: "Software Issue",
    44: "Software Issue",
    51: "Software Issue",
    48: "Software Issue",
    45: "Software Issue",
    43: "Software Issue",
    50: "Software Issue",

    # ── Hardware ───────────────────────────────────────────
     7: "Hardware Issue",
    14: "Hardware Issue",
    29: "Hardware Issue",
    38: "Hardware Issue",
    57: "Hardware Issue",
    56: "Hardware Issue",
    49: "Hardware Issue",
    37: "Hardware Issue",
    19: "Hardware Issue",
    16: "Hardware Issue",

    # ── Network ────────────────────────────────────────────
    22: "Network Issue",
    55: "Network Issue",
    17: "Network Issue",
    15: "Network Issue",
    21: "Network Issue",
    18: "Network Issue",
    27: "Network Issue",
    54: "Network Issue",

    # ── Security ───────────────────────────────────────────
     0: "Security Issue",
    28: "Security Issue",
    35: "Security Issue",
    25: "Security Issue",
    20: "Security Issue",

    # ── Data Recovery ──────────────────────────────────────
    40: "Recovering Issue",
    39: "Recovering Issue",
    47: "Recovering Issue",
    34: "Recovering Issue",
    36: "Recovering Issue",
    46: "Recovering Issue",
    30: "Recovering Issue",
    32: "Recovering Issue",
    26: "Recovering Issue",

    # ── Application ────────────────────────────────────────
     2: "Application Crash",
    24: "Application Issue",

    # ── Firmware / Updates ─────────────────────────────────
    12: "Firmware Update Error",

    # ── Battery / Charging ─────────────────────────────────
     6: "Battery Life Issue",
     1: "Charging Issue",

    # ── Troubleshooting (generic) ──────────────────────────
    33: "Troubleshooting",
    53: "Troubleshooting",
    52: "Troubleshooting",

    # ── Guidance / Config ──────────────────────────────────
     3: "Guidance Request",
    41: "Guidance Request",
    42: "Configuration Issue",

    # ── Productivity ───────────────────────────────────────
    31: "Productivity Issue",

    # ── Urgent / Escalations ───────────────────────────────
     9: "Urgent Support Request",
    10: "Critical Assistance Needed",
     8: "Unresolved Issue",

    # ── Other ──────────────────────────────────────────────
     5: "Factory Reset",
    13: "Error Message",
}

# Apply manual labels; fall back to auto keyword label for any unlisted cluster
df["cluster_label"] = df["cluster"].map(MANUAL_LABELS).fillna(df["cluster_label"])
df.loc[df["cluster"] == -1, "cluster_label"] = "noise"

# =====================================================
# SILHOUETTE SCORE
# =====================================================

mask      = labels != -1
sil_score = None
if len(set(labels[mask])) > 1:
    sil_score = silhouette_score(X_umap[mask], labels[mask])
    print(f"\nSilhouette Score: {round(sil_score, 4)}")

# =====================================================
# HOTSPOTS
# =====================================================

hotspots = (
    df[df["cluster"] != -1]
    .groupby(["cluster", "cluster_label","Tech_City"])
    .size()
    .reset_index(name="ticket_count")
    .sort_values(by="ticket_count", ascending=False)
)

print("\n")
print(SEP_WIDE)
print("TOP HOTSPOTS")
print(SEP_WIDE)
print(hotspots.head(20).to_string(index=False))

# =====================================================
# NOISE
# =====================================================

noise_tickets = df[df["cluster"] == -1].copy()
print(f"\nNoise Tickets: {len(noise_tickets)}")

# =====================================================
# TXT REPORT
# =====================================================

def write_txt_report(path, cluster_details, cluster_sizes, hotspots,
                     noise_tickets, sil_score):
    SEP1 = "=" * 90
    SEP2 = "-" * 90
    SEP3 = "·" * 70

    with open(path, "w", encoding="utf-8") as f:

        f.write(SEP1 + "\n")
        f.write("TICKET CLUSTER ANALYSIS REPORT\n")
        f.write(SEP1 + "\n")
        f.write(f"Total Clusters  : {len(cluster_details)}\n")
        f.write(f"Noise Tickets   : {len(noise_tickets)}\n")
        if sil_score is not None:
            f.write(f"Silhouette Score: {round(sil_score, 4)}\n")
        f.write("\n")

        sorted_clusters = sorted(
            cluster_details.items(),
            key=lambda x: x[1]["size"],
            reverse=True
        )

        for cluster_id, detail in sorted_clusters:

            manual_label = MANUAL_LABELS.get(cluster_id, detail["label"])

            f.write(SEP1 + "\n")
            f.write(
                f"CLUSTER {cluster_id:>3}  |  "
                f"Tickets: {detail['size']:>5}  |  "
                f"Label: {manual_label.upper()}\n"
            )
            f.write(SEP1 + "\n")

            f.write("KEYWORDS (rank | term | tf_score):\n")
            for rank, (word, score) in enumerate(detail["keywords"], start=1):
                f.write(f"  {rank:>2}. {word:<40}  {int(score)}\n")

            f.write(
                f"\nCentroid Distance Range: "
                f"{detail['dist'][0]:.4f} – {detail['dist'][1]:.4f}\n"
            )

            f.write(f"\nMOST CENTRAL TICKETS (up to 5 unique — full text):\n")
            f.write(SEP2 + "\n")
            for t_idx, ticket in enumerate(detail["tickets"], start=1):
                f.write(f"[{t_idx}] {ticket}\n")
                f.write(SEP3 + "\n")

            f.write("\n")

        f.write(SEP1 + "\n")
        f.write("ALL HOTSPOTS (sorted by ticket volume)\n")
        f.write(SEP1 + "\n")
        for _, row in hotspots.iterrows():
            f.write(
                f"  Cluster {int(row['cluster']):>3}  |  "
                f"{row['cluster_label']:<35}  |  "
                f"Tickets: {int(row['ticket_count'])}\n"
            )

        f.write(f"\n{SEP1}\n")
        f.write(f"NOISE TICKETS (total: {len(noise_tickets)})\n")
        f.write(SEP1 + "\n")
        for i, (_, row) in enumerate(noise_tickets.iterrows(), start=1):
            f.write(f"[{i}] {str(row.get('Issue_Only', ''))}\n")
            f.write(SEP3 + "\n")

    print(f"\nTXT report saved → {path}")


write_txt_report(
    "cluster_report.txt",
    cluster_details,
    cluster_sizes,
    hotspots,
    noise_tickets,
    sil_score,
)

# =====================================================
# SUPERVISED TRAINING DATASET
# Includes Tech_City as metadata alongside the label.
# Noise rows are excluded — they have no reliable label.
# =====================================================

training_df = (
    df[df["cluster"] != -1][[
        "Tech_City",
        "Ticket Description",
        "Issue_Only",
        "cluster_label",
    ]]
    .copy()
    .reset_index(drop=True)
)

# ── Save the row indices that went into training_df ───────────────
# This lets you slice ticket_embeddings.npy to match training_df
# exactly in the next phase:
#   X_train = np.load("ticket_embeddings.npy")[training_indices]
training_indices = df[df["cluster"] != -1].index.to_numpy()
np.save("training_indices.npy", training_indices)
print(f"Training indices saved → training_indices.npy  ({len(training_indices)} rows)")

print(f"\nTraining dataset size : {len(training_df)} rows")
print(f"Label distribution:\n{training_df['cluster_label'].value_counts().to_string()}")

# =====================================================
# EXPORT (CSV / XLSX)
# =====================================================

summary_df = pd.DataFrame(cluster_summary)

# ── original outputs (unchanged) ─────────────────────────────────
summary_df.to_csv("cluster_summary.csv",    index=False)
hotspots.to_csv("cluster_hotspots.csv",     index=False)
df.to_csv("clustered_tickets.csv",          index=False)
noise_tickets.to_csv("noise_tickets.csv",   index=False)

# ── new supervised training outputs ──────────────────────────────
training_df.to_csv("ticket_training_dataset.csv", index=False)

with pd.ExcelWriter("ticket_clustering_report.xlsx") as writer:
    df.to_excel(writer,            sheet_name="Clustered Tickets", index=False)
    summary_df.to_excel(writer,    sheet_name="Cluster Summary",   index=False)
    hotspots.to_excel(writer,      sheet_name="Hotspots",          index=False)
    noise_tickets.to_excel(writer, sheet_name="Noise Tickets",     index=False)
    training_df.to_excel(writer,   sheet_name="Training Dataset",  index=False)

training_df.to_excel("ticket_training_dataset.xlsx", index=False)

print("\nFiles Generated:")
print("1.  clustered_tickets.csv")
print("2.  cluster_summary.csv")
print("3.  cluster_hotspots.csv")
print("4.  noise_tickets.csv")
print("5.  ticket_clustering_report.xlsx  ← includes 'Training Dataset' sheet")
print("6.  cluster_report.txt")
print("7.  ticket_training_dataset.csv")
print("8.  ticket_training_dataset.xlsx")
print("9.  ticket_embeddings.npy          ← all rows, shape (N, 768)")
print("10. training_indices.npy           ← row positions of non-noise tickets")

# =====================================================
# USAGE NOTE — next phase classifier
# =====================================================
#
# Option A — use raw text (any sklearn / transformers classifier):
#   X = training_df["Ticket Description"]
#   y = training_df["cluster_label"]
#
# Option B — reuse saved embeddings (fastest, no re-encoding):
#   embeddings      = np.load("ticket_embeddings.npy")
#   training_indices = np.load("training_indices.npy")
#   X = embeddings[training_indices]          # shape: (n_train, 768)
#   y = training_df["cluster_label"].values
#
# Tech_City is metadata — use it for stratified splits or
# city-level error analysis, not as a model feature.
# =====================================================

print("\nDone.")


# print(
#     df[df["cluster_label"] == "access"]
#     ["cluster"]
#     .value_counts()
# )