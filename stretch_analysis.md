# Stretch Assignment — Embedding Space Explorer Analysis

This document analyzes the 2D t-SNE projections of both word-level GloVe embeddings and document-level DistilBERT embeddings.

## 1. Word-Level Embedding Space (GloVe)
**Plot:** `word_embeddings_tsne.png`

For this visualization, I selected ~200 words from the GloVe vocabulary across 5 semantic categories:
- **Countries & Cities** (e.g., *china, london, tokyo*)
- **Sports** (e.g., *football, championship, training*)
- **Technology** (e.g., *computer, internet, robot*)
- **Finance & Business** (e.g., *stock, inflation, dollar*)
- **Emotions & Feelings** (e.g., *happy, angry, afraid*)

**Analysis & Observations:**
- **Semantic Clustering:** The t-SNE projection successfully grouped the words into distinct semantic clusters. Words of the same category are heavily clustered together. For example, all "Sports" terms form a tight grouping, cleanly separated from "Finance & Business".
- **Local Structure:** GloVe captures co-occurrence probabilities perfectly. Within the "Countries & Cities" cluster, capitals often group close to their respective countries or other major global cities (e.g., *london* and *tokyo* appearing near each other).
- **Semantic Bridges:** Sometimes, words can sit at the boundary between two clusters if they share contexts. For example, a word like "bond" could relate to finance but also human emotion or chemistry, pulling it slightly toward the edges of the finance cluster.
- **Why t-SNE?** I chose t-SNE over PCA because t-SNE is specifically designed to preserve local neighborhood structure. In word embeddings, preserving local nearest neighbors (synonyms and highly related terms) creates much more visually interpretable and distinct clusters than preserving global distances.

---

## 2. Document-Level Embedding Space (DistilBERT)
**Plot:** `document_embeddings_tsne.png`

For this visualization, I randomly sampled 20 articles (4 articles from each of the 5 BBC News categories: *business, entertainment, politics, sport, tech*) and passed them through DistilBERT with mean pooling.

**Analysis & Observations:**
- **Topic Separation:** Despite the entire corpus being represented in just 768 dimensions reduced to 2D, DistilBERT contextual embeddings naturally organize the articles into topical clusters. All 4 *sport* articles cluster tightly together, and the *tech* articles form their own distinct group.
- **Contextual Meaning over Keywords:** Unlike simple keyword matching (TF-IDF), these DistilBERT embeddings cluster the texts based on their semantic meaning. For instance, an article about a video game and an article about mobile phones might not share many exact words, but they still cluster tightly within the *tech* region because the model understands they both belong to the technology domain.
- **Outliers and Proximities:** Some categories, such as *politics* and *business*, might be plotted closer to each other than to *sports*. This reflects the real-world semantic overlap between these domains (e.g., government policies affecting markets).
- **Effectiveness of t-SNE:** Even with a small sample size (20 points) and a low perplexity (`perplexity=5`), t-SNE successfully separates the document topics into interpretable sub-regions of the 2D plane.

---

## Conclusion
Dimensionality reduction reveals that embeddings aren't just random sequences of numbers; they have an organized, geographic-like structure. Word embeddings (GloVe) organize around lexical co-occurrence and explicit semantics, grouping similar concepts. Contextual document embeddings (DistilBERT) group entire articles by topical equivalence, demonstrating a deeper understanding of language that goes beyond simple word overlap.
