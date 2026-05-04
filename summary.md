# Lab 6B — Embeddings Comparison

## Summary
Implemented all six functions in `embeddings_lab.py` to compare TF-IDF, GloVe, and DistilBERT text representations on the BBC News corpus (1,000 articles, 5 categories). All 8 tests pass.

---

## Task 5 — Analysis

### Comparison Table: Top-3 Similar Texts Per Method

#### Query 1 — Politics: "former ni minister scott dies..."

| Rank | TF-IDF | GloVe | DistilBERT |
|------|--------|-------|------------|
| 1 | [sport] a year to remember for irish (0.27) | [politics] ex-pm lord callaghan dies (0.99) | [politics] profile: david blunkett (0.97) |
| 2 | [politics] brown and blair face new rift (0.26) | [politics] baron kinnock makes lords debut (0.99) | [politics] baron kinnock makes lords debut (0.96) |
| 3 | [politics] ex-pm lord callaghan dies (0.25) | [politics] tory stalking horse meyer dies (0.99) | [politics] profile: gordon brown (0.96) |

#### Query 2 — Sport: "wolves appoint hoddle as manager..."

| Rank | TF-IDF | GloVe | DistilBERT |
|------|--------|-------|------------|
| 1 | [sport] wolves appoint hoddle (0.82) | [sport] hodges announces rugby retirement (1.00) | [sport] redknapp poised for saints (0.98) |
| 2 | [sport] wenger signs new deal (0.24) | [sport] weir poised for sunderland move (1.00) | [sport] pearce keen on succeeding keegan (0.98) |
| 3 | [politics] brown and blair face rift (0.23) | [sport] pearce keen on succeeding keegan (0.99) | [sport] wolves appoint hoddle (0.97) |

#### Query 3 — Tech: "mobiles not media players yet..."

| Rank | TF-IDF | GloVe | DistilBERT |
|------|--------|-------|------------|
| 1 | [tech] mobiles not media players yet (1.00) | [tech] mobiles not media players yet (1.00) | [tech] mobiles not media players yet (1.00) |
| 2 | [tech] cheaper chip for mobiles (0.37) | [tech] doors open at biggest gadget fair (1.00) | [tech] cheaper chip for mobiles (0.97) |
| 3 | [tech] apple ipod family expands (0.37) | [tech] doors open at biggest gadget fair (1.00) | [tech] tv's future down the phone line (0.96) |

#### Query 4 — Business: "card fraudsters targeting web..."

| Rank | TF-IDF | GloVe | DistilBERT |
|------|--------|-------|------------|
| 1 | [business] cash gives way to flexible friend (0.30) | [tech] concerns over windows atms (0.99) | [business] cash gives way to flexible friend (0.97) |
| 2 | [politics] eu fraud clampdown urged (0.29) | [business] cash gives way to flexible friend (0.99) | [tech] bt program to beat dialler scams (0.96) |
| 3 | [business] s korean consumers spending (0.28) | [tech] britons fed up with net service (0.99) | [tech] tough rules for ringtone sellers (0.96) |

#### Query 5 — Entertainment: "uk tv channel rapped for csi ad..."

| Rank | TF-IDF | GloVe | DistilBERT |
|------|--------|-------|------------|
| 1 | [politics] blunkett sorry over murder plan (0.18) | [tech] the pirates with no profit motive (0.99) | [entertainment] muslim group attacks tv drama 24 (0.95) |
| 2 | [politics] brown and blair face rift (0.17) | [tech] blog picked as word of the year (0.99) | [tech] warning over tsunami aid website (0.95) |
| 3 | [politics] profile: gordon brown (0.17) | [tech] halo fans hope for sequel (0.99) | [entertainment] bets off after big brother leak (0.95) |

---

### 1. Where Do All Three Methods Agree?

**Tech query**: All three methods return top-3 results exclusively from the **tech** category. This is the only query where all methods fully agree on category. However, even within the tech category, the **specific articles** differ — TF-IDF picks "cheaper chip for mobiles" and "apple ipod family," GloVe picks "doors open at biggest gadget fair," and BERT picks "cheaper chip for mobiles" and "tv's future down the phone line." The methods agree on category but not on the exact articles, showing they capture different aspects of similarity.

**Sport query**: GloVe and BERT both return all sport articles, while TF-IDF pulls in one politics article. The two semantic methods agree on category more strongly than TF-IDF.

---

### 2. TF-IDF vs. DistilBERT Disagreement

The **entertainment query** ("uk tv channel rapped for csi ad") is the clearest example:

- **TF-IDF** returns all **politics** articles — it matches on shared keywords like "has," "the," common function words that appear in political texts. TF-IDF cannot understand that "tv channel" and "csi ad" relate to entertainment because it only sees keyword overlap.
- **DistilBERT** returns 2 **entertainment** articles and 1 tech article — it understands the semantic meaning (TV shows, media criticism) and correctly identifies related entertainment content like "muslim group attacks tv drama 24" and "bets off after big brother leak."

This demonstrates that **TF-IDF relies on keyword overlap** (surface-level word matching), while **DistilBERT captures semantic meaning** (understanding that TV dramas and channel regulations are related topics even when they share few exact words). BERT's contextual embeddings understand topic-level similarity, whereas TF-IDF is misled by common words that happen to overlap across categories.

---

### 3. OOV Rate Observation

| Metric | Value |
|--------|-------|
| Total unique words in corpus | 29,603 |
| OOV words (not in GloVe 50K vocab) | 12,917 |
| **OOV rate** | **43.6%** |

**Breakdown of OOV words:**

| OOV Type | Count | Examples |
|----------|-------|---------|
| Words with punctuation attached | 9,174 | `$1.07bn`, `says.`, `(bbc)` |
| Words containing digits | 1,961 | `$10`, `2005`, `1.3bn` |
| Proper nouns / domain terms | 1,782 | `blunkett`, `berlusconi`, `yukos` |

**Impact on GloVe averages**: The high OOV rate (43.6%) means GloVe embeddings are computed from roughly half the words, losing information from:
- **Numbers and financial figures**: Critical for business articles (e.g., "$1.3bn revenue" loses the amount)
- **Proper nouns**: Names of politicians, athletes, companies are skipped — these are often the most discriminative words for category
- **Punctuation artifacts**: Words with attached punctuation (e.g., `"says."`) are missed even though the base word exists in the vocabulary

This explains why GloVe's similarity scores cluster very tightly (0.99–1.00) — with so many words dropped, the remaining common words produce very similar averages across texts, reducing GloVe's discriminative power.
