# The Meanings of *Commodity* in Early Modern English Print

IDS 570 — Text as Data · Term Project 

**Research question:** How is the meaning of *commodity* constructed and varied across the course corpus of 615 EEBO-TCP texts (c. 1560–1660)?

**Central finding:** *Commodity* carries two meanings, organised by discourse rather than by word form: an older sense of *advantage / benefit* in religious, moral, political and historical writing, and a commercial sense of *goods* in geographic, colonial and economic writing. The goods sense splits into a concrete, place-bound register and an abstract, economic one.

## Methods

| Step | Method | Notebook |
|---|---|---|
| 1 | Corpus cleaning, keyword extraction (spelling-tolerant), context windows (±2 sentences, max ±60 words) | `01_data_prep.ipynb` |
| 2 | Named Entity Recognition with spaCy (`en_core_web_sm`), focus on places and nationalities | `02_ner.ipynb` |
| 3a | BERT embedding extraction (`bert-base-uncased`, mean of last 4 layers), run on a Google Colab T4 GPU | `03a_bert_embeddings_colab.py` |
| 3 | PCA + k-means clustering (k = 3), UMAP visualisation, cluster interpretation | `03_bert.ipynb` |
| 4 | Weak labelling (keyword and phrase rules), logistic regression with masked seed words, grouped evaluation, manual gold sample | `04_classification.ipynb` |
| 5 | Integration of all results, document meaning map, close-reading passages | `05_synthesis.ipynb` |

## Key results

- 7,498 occurrences of *commodity* in 376 of 615 documents
- BERT finds three usage types: concrete goods (35%), benefit (40%), economic category (24%)
- Weak-label precision on a manual check: 92% (GOODS), 96% (BENEFIT)
- Gold-sample performance (95 manually labelled contexts): logistic regression on TF-IDF 0.827 macro-F1; on BERT embeddings 0.911
- Final distribution: 69% GOODS, 31% BENEFIT, ranging from 2–6% BENEFIT in mercantile treatises to 82–87% in religious writing

## Repository structure

```
term-project/
├── data/
│   ├── raw/          # course corpus .txt files (not committed)
│   ├── processed/    # context windows, NER output, clusters, predictions
│   └── manual/       # manually checked rule sample (50) and gold sample (100)
├── notebooks/        # analysis notebooks, run in order 01 → 05
├── outputs/
│   ├── figures/      # all figures used in the report
│   └── tables/       # all result tables
├── requirements.txt
└── README.md
```

## How to reproduce

```bash
python -m venv .venv
.venv\Scripts\activate            # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

1. Copy the 622 corpus `.txt` files from Canvas into `data/raw/`.
2. Run the notebooks in order from the `notebooks/` folder.
3. BERT embeddings (`data/processed/bert_embeddings_bert-base-uncased.npy`, not committed because of its size) are created by `03a_bert_embeddings_colab.py` on a GPU. If the file is missing, `03_bert.ipynb` computes them locally (2–3 hours on CPU).