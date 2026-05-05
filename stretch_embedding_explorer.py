"""
Stretch Assignment — Embedding Space Explorer

Visualize word-level GloVe and document-level DistilBERT embeddings
in 2D using t-SNE, revealing semantic structure in embedding space.
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE

from embeddings_lab import load_glove, extract_bert_embedding


# ── Word Categories (200 words, 5 categories × 40 words each) ──────────

WORD_CATEGORIES = {
    "Countries & Cities": [
        "china", "japan", "india", "brazil", "germany", "france", "russia",
        "canada", "australia", "mexico", "italy", "spain", "turkey", "egypt",
        "nigeria", "argentina", "sweden", "norway", "poland", "korea",
        "london", "paris", "tokyo", "berlin", "moscow", "sydney", "cairo",
        "rome", "madrid", "toronto", "mumbai", "beijing", "dubai", "vienna",
        "prague", "bangkok", "oslo", "dublin", "lisbon", "amsterdam",
    ],
    "Sports": [
        "football", "basketball", "tennis", "cricket", "baseball", "soccer",
        "golf", "rugby", "boxing", "swimming", "volleyball", "hockey",
        "cycling", "wrestling", "surfing", "marathon", "stadium", "coach",
        "referee", "championship", "tournament", "league", "player", "athlete",
        "goalkeeper", "midfielder", "striker", "defender", "trophy", "medal",
        "score", "goal", "penalty", "tackle", "sprint", "relay", "javelin",
        "hurdle", "fitness", "training",
    ],
    "Technology": [
        "computer", "software", "internet", "algorithm", "database", "server",
        "network", "processor", "keyboard", "monitor", "laptop", "smartphone",
        "tablet", "bluetooth", "wireless", "download", "upload", "browser",
        "website", "programming", "encryption", "firewall", "bandwidth",
        "robot", "automation", "digital", "pixel", "binary", "cloud",
        "streaming", "silicon", "transistor", "microchip", "ethernet",
        "router", "protocol", "cache", "compiler", "debug", "interface",
    ],
    "Finance & Business": [
        "stock", "market", "investment", "profit", "revenue", "dividend",
        "inflation", "recession", "banking", "mortgage", "insurance", "tax",
        "budget", "debt", "credit", "loan", "interest", "currency", "dollar",
        "euro", "shareholder", "portfolio", "asset", "liability", "equity",
        "bond", "commodity", "export", "import", "trade", "entrepreneur",
        "startup", "merger", "acquisition", "bankruptcy", "audit", "accounting",
        "salary", "pension", "subsidy",
    ],
    "Emotions & Feelings": [
        "happy", "sad", "angry", "excited", "afraid", "anxious", "calm",
        "nervous", "proud", "guilty", "jealous", "lonely", "grateful",
        "hopeful", "confused", "surprised", "disgusted", "embarrassed",
        "frustrated", "delighted", "miserable", "cheerful", "furious",
        "terrified", "ashamed", "confident", "depressed", "enthusiastic",
        "peaceful", "worried", "bored", "amused", "curious", "tender",
        "hostile", "passionate", "sympathetic", "optimistic", "pessimistic",
        "indifferent",
    ],
}

# Category colors
CATEGORY_COLORS = {
    "Countries & Cities": "#e63946",
    "Sports": "#2a9d8f",
    "Technology": "#457b9d",
    "Finance & Business": "#e9c46a",
    "Emotions & Feelings": "#f4a261",
}

# Words to annotate (10+ notable words across categories)
ANNOTATE_WORDS = [
    "china", "london", "tokyo", "football", "championship", "computer",
    "internet", "robot", "stock", "inflation", "dollar", "happy",
    "angry", "afraid", "curious", "training", "cloud", "bond",
]


def create_word_embedding_plot(glove_embeddings):
    """Create a 2D scatter plot of 200 GloVe word vectors using t-SNE."""

    # Collect words and vectors
    words = []
    vectors = []
    categories = []
    colors = []

    for category, word_list in WORD_CATEGORIES.items():
        for word in word_list:
            if word in glove_embeddings:
                words.append(word)
                vectors.append(glove_embeddings[word])
                categories.append(category)
                colors.append(CATEGORY_COLORS[category])

    print(f"Found {len(words)} words in GloVe vocabulary out of 200 selected")
    vectors_array = np.array(vectors)

    # Apply t-SNE (perplexity=30 balances local/global structure for 200 points)
    tsne = TSNE(n_components=2, perplexity=30, random_state=42)
    vectors_2d = tsne.fit_transform(vectors_array)

    # Create the plot
    fig, ax = plt.subplots(figsize=(16, 12))
    fig.patch.set_facecolor('#1a1a2e')
    ax.set_facecolor('#16213e')

    # Plot each category
    for category in WORD_CATEGORIES:
        mask = [c == category for c in categories]
        x = vectors_2d[mask, 0]
        y = vectors_2d[mask, 1]
        ax.scatter(x, y, c=CATEGORY_COLORS[category], label=category,
                   s=60, alpha=0.8, edgecolors='white', linewidth=0.5)

    # Annotate notable words
    for i, word in enumerate(words):
        if word in ANNOTATE_WORDS:
            ax.annotate(word, (vectors_2d[i, 0], vectors_2d[i, 1]),
                        fontsize=9, fontweight='bold', color='white',
                        textcoords="offset points", xytext=(5, 5),
                        bbox=dict(boxstyle='round,pad=0.2',
                                  facecolor=colors[i], alpha=0.7))

    ax.set_title("GloVe Word Embeddings — t-SNE 2D Projection (200 Words, 5 Categories)",
                 fontsize=16, fontweight='bold', color='white', pad=20)
    ax.set_xlabel("t-SNE Dimension 1", fontsize=12, color='white')
    ax.set_ylabel("t-SNE Dimension 2", fontsize=12, color='white')
    ax.tick_params(colors='white')
    ax.legend(loc='upper right', fontsize=11, facecolor='#1a1a2e',
              edgecolor='white', labelcolor='white')

    for spine in ax.spines.values():
        spine.set_color('white')
        spine.set_linewidth(0.5)

    plt.tight_layout()
    plt.savefig("word_embeddings_tsne.png", dpi=150, bbox_inches='tight',
                facecolor=fig.get_facecolor())
    plt.close()
    print("Saved: word_embeddings_tsne.png")

    return words, categories, vectors_2d


def create_document_embedding_plot():
    """Create a 2D scatter plot of 20 BBC News DistilBERT embeddings using t-SNE."""
    import torch
    from transformers import AutoTokenizer, AutoModel

    # Load data
    df = pd.read_csv("data/bbc_news.csv")

    # Select 20 articles: 4 per category
    selected = []
    for cat in df["category"].unique():
        cat_df = df[df["category"] == cat].head(4)
        selected.append(cat_df)
    selected_df = pd.concat(selected).reset_index(drop=True)

    print(f"\nSelected {len(selected_df)} articles for document embedding plot")
    print(f"Categories: {selected_df['category'].value_counts().to_dict()}")

    # Load DistilBERT
    tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")
    model = AutoModel.from_pretrained("distilbert-base-uncased")
    model.eval()

    # Compute embeddings
    texts = selected_df["text"].tolist()
    categories = selected_df["category"].tolist()

    print("Computing DistilBERT embeddings for 20 articles...")
    embeddings = []
    for i, text in enumerate(texts):
        emb = extract_bert_embedding(text, tokenizer, model)
        embeddings.append(emb)
        print(f"  [{i+1}/20] {categories[i]}: {text[:50]}...")

    embeddings_array = np.array(embeddings)

    # Apply t-SNE (perplexity=5 for small dataset of 20 points)
    tsne = TSNE(n_components=2, perplexity=5, random_state=42)
    embeddings_2d = tsne.fit_transform(embeddings_array)

    # Category colors for BBC News
    doc_colors = {
        "business": "#e9c46a",
        "entertainment": "#f4a261",
        "politics": "#e63946",
        "sport": "#2a9d8f",
        "tech": "#457b9d",
    }

    # Create the plot
    fig, ax = plt.subplots(figsize=(16, 12))
    fig.patch.set_facecolor('#1a1a2e')
    ax.set_facecolor('#16213e')

    # Plot each category
    for cat in doc_colors:
        mask = [c == cat for c in categories]
        x = embeddings_2d[mask, 0]
        y = embeddings_2d[mask, 1]
        ax.scatter(x, y, c=doc_colors[cat], label=cat.capitalize(),
                   s=120, alpha=0.9, edgecolors='white', linewidth=1.0,
                   zorder=5)

    # Annotate each point with short text label
    for i, text in enumerate(texts):
        label = text[:30] + "..."
        ax.annotate(label, (embeddings_2d[i, 0], embeddings_2d[i, 1]),
                    fontsize=7, color='white', alpha=0.9,
                    textcoords="offset points", xytext=(8, 4),
                    bbox=dict(boxstyle='round,pad=0.2',
                              facecolor=doc_colors[categories[i]], alpha=0.5))

    ax.set_title("BBC News Article Embeddings — DistilBERT + t-SNE 2D Projection (20 Articles)",
                 fontsize=15, fontweight='bold', color='white', pad=20)
    ax.set_xlabel("t-SNE Dimension 1", fontsize=12, color='white')
    ax.set_ylabel("t-SNE Dimension 2", fontsize=12, color='white')
    ax.tick_params(colors='white')
    ax.legend(loc='upper right', fontsize=12, facecolor='#1a1a2e',
              edgecolor='white', labelcolor='white')

    for spine in ax.spines.values():
        spine.set_color('white')
        spine.set_linewidth(0.5)

    plt.tight_layout()
    plt.savefig("document_embeddings_tsne.png", dpi=150, bbox_inches='tight',
                facecolor=fig.get_facecolor())
    plt.close()
    print("Saved: document_embeddings_tsne.png")

    return texts, categories, embeddings_2d


if __name__ == "__main__":
    print("=" * 60)
    print("Embedding Space Explorer — Stretch Assignment")
    print("=" * 60)

    # Part 1: Word embeddings
    print("\n--- Part 1: GloVe Word Embeddings ---")
    glove = load_glove("data/glove_50k_50d.txt")
    print(f"Loaded {len(glove)} GloVe vectors")
    word_data = create_word_embedding_plot(glove)

    # Part 2: Document embeddings
    print("\n--- Part 2: DistilBERT Document Embeddings ---")
    doc_data = create_document_embedding_plot()

    print("\n" + "=" * 60)
    print("Done! Generated plots:")
    print("  1. word_embeddings_tsne.png")
    print("  2. document_embeddings_tsne.png")
    print("=" * 60)
