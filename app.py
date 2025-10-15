# file: app.py
from flask import Flask, request, render_template
import pickle
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

app = Flask(__name__)

# 1️⃣ Load saved sentences and embeddings
with open("sentences.pkl", "rb") as f:
    sentences = pickle.load(f)

with open("embeddings.pkl", "rb") as f:
    embeddings = pickle.load(f)

# 2️⃣ Load the same embedding model
model = SentenceTransformer('all-MiniLM-L6-v2')

@app.route("/", methods=["GET", "POST"])
def home():
    results = []
    query = ""
    if request.method == "POST":
        query = request.form["query"]
        query_emb = model.encode([query])  # embed the query
        similarities = cosine_similarity(query_emb, embeddings)[0]  # compare with saved embeddings
        top_indices = np.argsort(similarities)[::-1][:5]  # top 5 results

        for idx in top_indices:
            results.append({
                "sentence": sentences[idx],
                "score": f"{similarities[idx]:.4f}"
            })

    return render_template("index.html", results=results, query=query)

if __name__ == "__main__":
    app.run(debug=True)
