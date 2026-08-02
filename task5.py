'''
To make the program complete faster within the time frame provided by coursework guidelines.
I have optimised loops, used numpy (as it uses C internally faster than python), concurrent running, caching, precomputed values.
With 16gb Ram Mac M2 system, the program completes within an hour.
The program is coded for speed and uses memory for faster processing as the coursework suggests for a program to run within an hour.
The coursework did not mention any system requirements so the program assumes it will run on a system with
16gb Ram and decent processor.
'''

import math
import csv
import re
import os
import pickle
import urllib.request
import zipfile
import ssl
import numpy as np
from collections import defaultdict, Counter

# Configurations
INDEX_FILE = 'inverted_index.pkl'
TRAIN_FILE = 'train-data.tsv'
VALID_FILE = 'validation-data.tsv'

# fastText 
# 300-dimensional vectors trained on Wikipedia + news (1M vocab)
FASTTEXT_URL = 'https://dl.fbaipublicfiles.com/fasttext/vectors-english/wiki-news-300d-1M.vec.zip'
FASTTEXT_ZIP = 'wiki-news-300d-1M.vec.zip'
FASTTEXT_TXT = 'wiki-news-300d-1M.vec'
EMBED_DIM = 300

# Suppress SSL verification for embedding download on macOS
ssl._create_default_https_context = ssl._create_unverified_context

# NLTK Stopwords
try:
    import nltk
    STOP_WORDS = set(nltk.corpus.stopwords.words('english'))
except LookupError:
    nltk.download('stopwords')
    STOP_WORDS = set(nltk.corpus.stopwords.words('english'))
except Exception:
    STOP_WORDS = set()


# Preprocessing
# (consistent with task1 / task2 / task3 / task4)
def preprocess(text):
    text = str(text).lower()
    tokens = re.findall(r'[a-z]+', text)
    tokens = [t for t in tokens if t not in STOP_WORDS]
    return tokens


# D13- METRICS

def calculate_ap(y_true, y_scores, k=None):
    """
    Average Precision (AP).
    y_true  : list of relevance labels (1.0 = relevant, 0.0 = not relevant)
    y_scores: list of predicted scores (higher = more relevant)
    """
    if not y_true:
        return 0.0

    # Sort by descending predicted score
    combined = sorted(zip(y_scores, y_true), key=lambda x: x[0], reverse=True)
    num_relevant = sum(1 for _, truth in combined if truth == 1.0)
    if num_relevant == 0:
        return 0.0

    if k is not None:
        combined = combined[:k]

    ap = 0.0
    correct_preds = 0
    for i, (_, truth) in enumerate(combined):
        if truth == 1.0:
            correct_preds += 1
            precision_at_k = correct_preds / (i + 1)
            ap += precision_at_k

    return ap / num_relevant


def calculate_ndcg(y_true, y_scores, k=None):
    """
    Normalised Discounted Cumulative Gain (NDCG).
    Gain function: binary relevance (0 or 1) used directly.
    """
    if not y_true:
        return 0.0

    # DCG: rank by predicted score
    combined = sorted(zip(y_scores, y_true), key=lambda x: x[0], reverse=True)
    if k is not None:
        combined = combined[:k]
    dcg = sum(truth / math.log2(i + 2) for i, (_, truth) in enumerate(combined))

    # IDCG: ideal ranking (all relevant docs at the top)
    ideal_true = sorted(y_true, reverse=True)
    if k is not None:
        ideal_true = ideal_true[:k]
    idcg = sum(truth / math.log2(i + 2) for i, truth in enumerate(ideal_true))

    if idcg == 0.0:
        return 0.0
    return dcg / idcg


def evaluate_metrics(results_dict, k=None):
    """
    Compute MAP and Mean NDCG across all queries.
    results_dict: qid -> (list[y_true], list[y_scores])
    """
    aps   = []
    ndcgs = []
    for qid, (y_true, y_scores) in results_dict.items():
        aps.append(calculate_ap(y_true, y_scores, k))
        ndcgs.append(calculate_ndcg(y_true, y_scores, k))

    map_score = sum(aps) / len(aps) if aps else 0.0
    mean_ndcg = sum(ndcgs) / len(ndcgs) if ndcgs else 0.0
    return map_score, mean_ndcg


# D13– BM25 OPTIMISATION

class BM25Scorer:
    def __init__(self, index_file, k1=1.2, b=0.75):
        with open(index_file, 'rb') as f:
            idx = pickle.load(f)

        inverted_index = idx['inverted_index']
        self.avg_dl= idx['avg_doc_length']
        self.num_docs= idx['num_docs']
        self.k1= k1
        self.b= b

        # Pre-compute IDF for every term in the index
        # Robertson-Sparck Jones IDF: log((N - df + 0.5) / (df + 0.5))
        self.idf = {}
        for term, postings in inverted_index.items():
            df= len(postings)
            val = (self.num_docs - df + 0.5) / (df + 0.5)
            self.idf[term] = math.log(val) if val > 0 else 0.01

    def set_params(self, k1, b):
        self.k1 = k1
        self.b  = b

    def score(self, query_tokens, passage_tokens, query_counts=None, passage_counts=None):
        """BM25 score for a (query, passage) pair incorporating query term frequencies."""
        dl= len(passage_tokens)
        if passage_counts is None:
            passage_counts = Counter(passage_tokens)
        if query_counts is None:
            query_counts = Counter(query_tokens)

        score = 0.0
        for term, q_tf in query_counts.items(): 
            if term not in self.idf:
                continue
            tf_d = passage_counts.get(term, 0)
            if tf_d == 0:
                continue

            term_idf = self.idf[term]
            num= tf_d * (self.k1 + 1)
            den= tf_d + self.k1 * (1.0 - self.b + self.b * (dl / self.avg_dl))
            score += term_idf * (num / den) * q_tf

        return score


def stream_dataset(filepath, limit=None):
    with open(filepath, 'r', encoding='utf-8') as f:
        reader = csv.reader(f, delimiter='\t', quoting=csv.QUOTE_NONE)
        next(reader)                            # skip header
        count = 0
        for row in reader:
            if len(row) < 5:
                continue
            qid, pid, query, passage, relevancy = (
                row[0], row[1], row[2], row[3], float(row[4])
            )
            yield qid, pid, query, passage, relevancy
            count += 1
            if limit and count >= limit:
                break


def sample_training_data(filepath, target_queries=None):
    """
    Load all (qid, pid, query, passage, relevance) rows for queries
    that contain at least one relevant passage.
    target_queries=None loads all such queries (full training set).
    """
    # First pass: collect qids that have at least one positive label
    pos_qids = set()
    with open(filepath, 'r', encoding='utf-8') as f:
        reader = csv.reader(f, delimiter='\t', quoting=csv.QUOTE_NONE)
        next(reader)
        for row in reader:
            if len(row) >= 5 and float(row[4]) > 0.0:
                pos_qids.add(row[0])
                if target_queries is not None and len(pos_qids) >= target_queries:
                    break

    # Second pass: collect all rows for those qids
    dataset = []
    with open(filepath, 'r', encoding='utf-8') as f:
        reader = csv.reader(f, delimiter='\t', quoting=csv.QUOTE_NONE)
        next(reader)
        for row in reader:
            if len(row) >= 5 and row[0] in pos_qids:
                dataset.append((row[0], row[1], row[2], row[3], float(row[4])))

    return dataset


# D14– WORD EMBEDDINGS (fastText) & LOGISTIC REGRESSION
def download_embeddings():
    """Download fastText vectors if not already present."""
    if not os.path.exists(FASTTEXT_TXT):
        print("Downloading fastText vectors (~600 MB zip, please wait)...")
        urllib.request.urlretrieve(FASTTEXT_URL, FASTTEXT_ZIP)
        with zipfile.ZipFile(FASTTEXT_ZIP, 'r') as zf:
            zf.extract(FASTTEXT_TXT)
        os.remove(FASTTEXT_ZIP)
        print("Download complete.")


def load_embeddings():
    """
    Load fastText word vectors into a dict {word: [float, ...]}.
    The .vec file format is identical to GloVe: one word + values per line.
    The first line of fastText .vec files is a header (vocab_size dim) — skipped.
    """
    download_embeddings()
    print("Loading fastText embeddings into memory...")
    embeddings = {}
    with open(FASTTEXT_TXT, 'r', encoding='utf-8') as f:
        first_line = f.readline().strip().split()
        # fastText .vec files begin with "<vocab_size> <dim>" — skip it
        # If the first token is not a digit it is a word (GloVe-style) — put it back
        if not first_line[0].isdigit():
            word = first_line[0]
            vector = [float(x) for x in first_line[1:]]
            if len(vector) == EMBED_DIM:
                embeddings[word] = np.array(vector, dtype=np.float32)

        for line in f:
            parts = line.rstrip().split(' ')
            word = parts[0]
            vector = [float(x) for x in parts[1:]]
            if len(vector) == EMBED_DIM:
                embeddings[word] = np.array(vector, dtype=np.float32)

    print(f"Loaded {len(embeddings):,} word vectors (dim={EMBED_DIM}).")
    return embeddings


def get_sentence_embedding(tokens, embeddings_dict):
    """
    Average the embeddings of all tokens that exist in the vocabulary.
    Returns a zero vector if no token is found.
    """
    vecs = [embeddings_dict[t] for t in tokens if t in embeddings_dict]
    if not vecs:
        return np.zeros(EMBED_DIM, dtype=np.float32)
    return np.mean(vecs, axis=0)




class LogisticRegression:
    """
    Binary logistic regression trained with stochastic gradient descent.
    Binary cross-entropy loss; gradient = (p - y) * x.
    """
    def __init__(self, input_dim, learning_rate=0.01):
        self.weights = np.zeros(input_dim, dtype=np.float32)
        self.bias = 0.0
        self.lr = learning_rate

    def sigmoid(self, z):
        # Clamp to avoid overflow
        z = np.clip(z, -250, 250)
        return 1.0 / (1.0 + np.exp(-z))

    def predict_proba(self, x):
        z = self.bias + np.dot(x, self.weights)
        return self.sigmoid(z)

    def train_step(self, x, y_true):
        """Mini-Batch vectorized SGD update; returns the binary cross-entropy loss."""
        y_pred = self.predict_proba(x)
        error = y_pred - y_true                    # gradient of BCE w.r.t. logit

        self.bias -= self.lr * np.mean(error)
        self.weights -= self.lr * np.dot(x.T, error) / len(y_true)

        # Binary cross-entropy loss (with epsilon for numerical stability)
        loss = -np.mean(
            y_true * np.log(y_pred + 1e-15) +
            (1 - y_true) * np.log(1 - y_pred + 1e-15)
        )
        return loss


def main():

    # D13– BM25 optimisation and evaluation
    print("\nD13: BM25 Optimisation & Evaluation\n")

    print("\nLoading inverted index...")
    bm25 = BM25Scorer(INDEX_FILE)

    print("Loading training data (all queries with at least one relevant passage)...")
    train_data = sample_training_data(TRAIN_FILE, target_queries=None)
    print(f" -> {len(train_data):,} candidate pairs loaded for tuning.")

    # Pre-process AND pre-compute BM25 term data in ONE combined loop
    # (previously two separate 4.3M-iteration loops)
    parsed_queries = {}
    parsed_passages = {}
    q_counter_cache = {}      # Cache Counter(q_toks) per unique query
    p_counter_cache = {}      # Cache Counter(p_toks) per unique passage

    print("Pre-computing term data for grid search...")
    precomputed = []          # list of (qid, rel, dl_ratio, idfs, tf_ds)
    avg_dl = bm25.avg_dl

    for qid, pid, query, passage, rel in train_data:
        # Tokenize (once per unique qid/pid)
        if qid not in parsed_queries:
            parsed_queries[qid] = preprocess(query)
            q_counter_cache[qid] = Counter(parsed_queries[qid])
        if pid not in parsed_passages:
            parsed_passages[pid] = preprocess(passage)
            p_counter_cache[pid] = Counter(parsed_passages[pid])

        # BM25 precomputation using cached Counters
        q_counts = q_counter_cache[qid]
        p_counts = p_counter_cache[pid]
        dl = len(parsed_passages[pid])
        dl_ratio = dl / avg_dl                    # precompute once, not 9× in grid

        idfs, tf_ds = [], []
        for term, q_tf in q_counts.items():
            if term in bm25.idf:
                tf_d = p_counts.get(term, 0)
                if tf_d > 0:
                    idfs.append(bm25.idf[term] * q_tf)
                    tf_ds.append(tf_d)
        if idfs:
            precomputed.append((
                qid, rel, dl_ratio,
                np.array(idfs, dtype=np.float32),
                np.array(tf_ds, dtype=np.float32)
            ))
        else:
            precomputed.append((qid, rel, dl_ratio, None, None))

    # Free counter caches — no longer needed after precomputation
    del q_counter_cache, p_counter_cache

    # Grid search over k1 and b
    k1_list = [1.2, 1.5, 2.0]
    b_list = [0.5, 0.75, 0.9]
    best_map = -1.0
    best_params = (1.2, 0.75)

    print("\nGrid Search over BM25 parameters:")
    print(f"  {'k1':>5}  {'b':>5}  {'MAP':>8}  {'NDCG':>8}")
    print("  " + "-" * 35)

    for k1 in k1_list:
        for b in b_list:
            results = defaultdict(lambda: ([], []))
            for qid, rel, dl_ratio, idfs, tf_ds in precomputed:
                if idfs is None:
                    score = 0.0
                else:
                    num = tf_ds * (k1 + 1.0)
                    den = tf_ds + k1 * (1.0 - b + b * dl_ratio)
                    score = float(np.dot(idfs, num / den))
                
                results[qid][0].append(rel)
                results[qid][1].append(score)

            map_val, ndcg_val = evaluate_metrics(results)
            print(f"  {k1:>5.1f}  {b:>5.2f}  {map_val:>8.4f}  {ndcg_val:>8.4f}")

            if map_val > best_map:
                best_map = map_val
                best_params = (k1, b)

    print(f"\n=> Best parameters: k1={best_params[0]}, b={best_params[1]}  (MAP={best_map:.4f})")
    bm25.set_params(*best_params)



    # D14 – Word embeddings + Logistic Regression
    print("\nD14: fastText Embeddings + Logistic Regression\n")

    embeddings = load_embeddings()
    # input_dim = 300 (query) + 300 (passage) + 1 (cosine_sim interaction feature!)
    input_dim  = (EMBED_DIM * 2) + 1

    # Train and evaluate for each learning rate
    learning_rates = [0.1, 0.01, 0.001]  
    print(f"\nTraining logistic regression (10 epochs, input_dim={input_dim})...")
    print("Using caching and concurrent evaluation to maximize speed")

    # Cache unique embeddings — iterate unique keys directly instead of 4.3M rows
    print("\nPrecomputing individual query and passage embeddings...")
    query_embeds = {qid: get_sentence_embedding(toks, embeddings)
                    for qid, toks in parsed_queries.items()}
    passage_embeds = {pid: get_sentence_embedding(toks, embeddings)
                      for pid, toks in parsed_passages.items()}

    print("Precalculating combined interaction features for all training pairs...")
    n_train = len(train_data)
    X_train = np.empty((n_train, input_dim), dtype=np.float32)
    y_train = np.empty(n_train, dtype=np.float32)
    for i, (qid, pid, _, _, rel) in enumerate(train_data):
        X_train[i, :EMBED_DIM] = query_embeds[qid]
        X_train[i, EMBED_DIM:2*EMBED_DIM] = passage_embeds[pid]
        y_train[i] = rel

    # Vectorised cosine similarity for ALL 4.3M pairs in one shot
    q_part = X_train[:, :EMBED_DIM]
    p_part = X_train[:, EMBED_DIM:2*EMBED_DIM]
    q_norms = np.linalg.norm(q_part, axis=1)
    p_norms = np.linalg.norm(p_part, axis=1)
    denom = q_norms * p_norms
    denom[denom == 0] = 1.0  # avoid division by zero
    X_train[:, -1] = np.sum(q_part * p_part, axis=1) / denom

    # Free per-id caches no longer needed
    del query_embeds, passage_embeds

    # Print class imbalance statistics
    num_ones = int(np.sum(y_train))
    num_zeros = n_train - num_ones
    print(f"\nClass Distribution in Training Set (Imbalance):")
    print(f"  Relevant pairs (1): {num_ones:,} ({(num_ones/n_train)*100:.2f}%)")
    print(f"  Non-Relevant pairs (0): {num_zeros:,} ({(num_zeros/n_train)*100:.2f}%)")

    trained_models = []
    batch_size = 4096
    for lr in learning_rates:
        print(f"\n--- Learning Rate: {lr} ---")
        model = LogisticRegression(input_dim, learning_rate=lr)

        for epoch in range(10):
            total_loss = 0.0

            num_batches = 0
            for start_idx in range(0, n_train, batch_size):
                end_idx = min(start_idx + batch_size, n_train)
                loss = model.train_step(X_train[start_idx:end_idx], y_train[start_idx:end_idx])
                total_loss += loss
                num_batches += 1

            avg_loss = total_loss / num_batches
            print(f"  Epoch {epoch + 1}/10  |  Avg Loss: {avg_loss:.5f}")

        trained_models.append((lr, model))

    # Evaluate both BM25 and LR models on validation set in a single pass
    print("\nEvaluating BM25 and Logistic Regression on validation-data.tsv (single pass)...")
    val_results_bm25 = defaultdict(lambda: ([], []))
    val_results_lr = {lr: defaultdict(lambda: ([], [])) for lr in learning_rates}
    q_tok_cache = {}
    p_tok_cache = {}
    q_cnt_cache = {}
    p_cnt_cache = {}
    q_emb_cache = {}
    p_emb_cache = {}

    batch_qids, batch_rels, batch_q_vecs, batch_p_vecs = [], [], [], []

    def flush_validation_batch():
        nonlocal batch_qids, batch_rels, batch_q_vecs, batch_p_vecs
        if not batch_q_vecs: return
        q_mat = np.array(batch_q_vecs, dtype=np.float32)
        p_mat = np.array(batch_p_vecs, dtype=np.float32)
        q_norms = np.linalg.norm(q_mat, axis=1)
        p_norms = np.linalg.norm(p_mat, axis=1)
        denom = q_norms * p_norms
        denom[denom == 0] = 1.0
        cos_sim = np.sum(q_mat * p_mat, axis=1) / denom
        X_val = np.column_stack([q_mat, p_mat, cos_sim])
        for lr, model in trained_models:
            scores = model.predict_proba(X_val)
            for i, qid in enumerate(batch_qids):
                val_results_lr[lr][qid][0].append(batch_rels[i])
                val_results_lr[lr][qid][1].append(float(scores[i]))
        batch_qids, batch_rels, batch_q_vecs, batch_p_vecs = [], [], [], []

    for count, (qid, pid, query, passage, rel) in enumerate(stream_dataset(VALID_FILE)):
        if count > 0 and count % 250_000 == 0:
            print(f"  Processed {count:,} validation rows...")
            flush_validation_batch()

        # Preprocess once per unique qid/pid
        if qid not in q_tok_cache:
            q_tok_cache[qid] = parsed_queries.get(qid) or preprocess(query)
        if pid not in p_tok_cache:
            p_tok_cache[pid] = parsed_passages.get(pid) or preprocess(passage)

        q_toks = q_tok_cache[qid]
        p_toks = p_tok_cache[pid]

        # BM25 scoring (with cached counters)
        if qid not in q_cnt_cache:
            q_cnt_cache[qid] = Counter(q_toks)
        if pid not in p_cnt_cache:
            p_cnt_cache[pid] = Counter(p_toks)
        bm25_score = bm25.score(q_toks, p_toks, q_cnt_cache[qid], p_cnt_cache[pid])
        val_results_bm25[qid][0].append(rel)
        val_results_bm25[qid][1].append(bm25_score)

        # LR feature computation
        if qid not in q_emb_cache:
            q_emb_cache[qid] = get_sentence_embedding(q_toks, embeddings)
        if pid not in p_emb_cache:
            p_emb_cache[pid] = get_sentence_embedding(p_toks, embeddings)

        batch_qids.append(qid)
        batch_rels.append(rel)
        batch_q_vecs.append(q_emb_cache[qid])
        batch_p_vecs.append(p_emb_cache[pid])

    flush_validation_batch()

    val_map, val_ndcg = evaluate_metrics(val_results_bm25)
    print(f"\n[BM25 Validation]  MAP: {val_map:.4f}  |  NDCG: {val_ndcg:.4f}")

    for lr, _ in trained_models:
        lr_map, lr_ndcg = evaluate_metrics(val_results_lr[lr])
        print(f"[LR={lr}] Validation  MAP: {lr_map:.4f}  |  NDCG: {lr_ndcg:.4f}")

    print("\nTask 5 complete.")


if __name__ == "__main__":
    main()