import joblib
from sentence_transformers import SentenceTransformer

# =====================================================
# LOAD MODEL
# =====================================================

print("Loading classifier...")

classifier = joblib.load(
    "linear_svc_ticket_classifier.pkl"
)

print("Loading embedding model...")

embedding_model = SentenceTransformer(
    "BAAI/bge-base-en-v1.5"
)

print("Ready!\n")

# =====================================================
# PREDICTION LOOP
# =====================================================

while True:

    ticket = input(
        "\nEnter Ticket Description (or 'quit'): "
    ).strip()

    if ticket.lower() in ["quit", "exit", "q"]:
        break

    embedding = embedding_model.encode(
        [ticket]
    )

    prediction = classifier.predict(
        embedding
    )[0]

    print("\nPredicted Category:")
    print("→", prediction)

print("\nDone.")