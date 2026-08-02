import pickle
import math
import csv
import re
import nltk
from collections import defaultdict, Counter

# Configuration
INDEX_FILE = 'inverted_index.pkl'
QUERIES_FILE = 'test-queries.tsv'
CANDIDATES_FILE = 'candidate-passages-top1000.tsv'
TFIDF_OUTPUT = 'tfidf.csv'
BM25_OUTPUT = 'bm25.csv'

# BM25 Parameters
K1= 1.2
K2= 100
B= 0.75

# Preprocessing (same as Task 1 & 2)
try:
    STOP_WORDS = set(nltk.corpus.stopwords.words('english'))
except LookupError:
    nltk.download('stopwords')
    STOP_WORDS = set(nltk.corpus.stopwords.words('english'))

def preprocess(text):
    text = text.lower()
    tokens = re.findall(r'[a-z]+', text)
    tokens = [t for t in tokens if t not in STOP_WORDS]
    return tokens

def load_index(filepath):
    print(f"Loading index and metadata from {filepath}...")
    with open(filepath, 'rb') as f:
        idx = pickle.load(f)
    print("Data loaded.")
    return idx

def calculate_tfidf_idf(inverted_index, num_docs):
    print("Calculating TF-IDF IDF values...")
    idf = {}
    for term, postings in inverted_index.items():
        idf[term] = math.log(num_docs / len(postings))
    return idf

def calculate_bm25_idf(inverted_index, num_docs):
    print("Calculating BM25 IDF values...")
    idf = {}
    for term, postings in inverted_index.items():
        df = len(postings)
        val = (num_docs - df + 0.5) / (df + 0.5)
        idf[term] = math.log(val) if val > 0 else 0.01 
    return idf

def get_passage_norms(inverted_index, tfidf_idf):
    print("Calculating passage norms for TF-IDF...")
    passage_sq_norms = defaultdict(float)
    
    for term, postings in inverted_index.items():
        term_idf = tfidf_idf.get(term, 0)
        for pid, tf in postings.items():
            passage_sq_norms[pid] += (tf * term_idf) ** 2
            
    passage_norms = {pid: math.sqrt(sq_norm) for pid, sq_norm in passage_sq_norms.items()}
    return passage_norms

def load_queries(filepath):
    print(f"Loading queries from {filepath}...")
    queries = []
    with open(filepath, 'r', encoding='utf-8') as f:
        reader = csv.reader(f, delimiter='\t', quoting=csv.QUOTE_NONE)
        for row in reader:
            if len(row) < 2:
                continue
            qid = row[0]
            query_text = row[1]
            queries.append((qid, query_text))
    return queries

def load_candidates(filepath):
    print(f"Loading candidate passages...")
    candidates = defaultdict(list)
    with open(filepath, 'r', encoding='utf-8') as f:
        reader = csv.reader(f, delimiter='\t', quoting=csv.QUOTE_NONE)
        for row in reader:
            if len(row) < 4:
                continue
            qid = row[0]
            pid = row[1]
            candidates[qid].append(pid)
    return candidates

def main():
    # 1. Load Data
    idx = load_index(INDEX_FILE)
    inverted_index = idx['inverted_index']
    passage_lengths = idx['doc_lengths']
    avg_dl = idx['avg_doc_length']
    num_docs = idx['num_docs']
    
    print(f"Total documents (N) = {num_docs}")
    print(f"Average Document Length (avg_dl) = {avg_dl:.4f}")
    
    # 2. Precompute IDF and Stats
    tfidf_idf = calculate_tfidf_idf(inverted_index, num_docs)
    bm25_idf = calculate_bm25_idf(inverted_index, num_docs)
    
    passage_norms = get_passage_norms(inverted_index, tfidf_idf)
    
    # 3. Load Queries and Candidates
    queries_data = load_queries(QUERIES_FILE)
    candidates_map = load_candidates(CANDIDATES_FILE)
    
    # 4. Processing
    tfidf_results = []
    bm25_results = []
    
    print("Retrieving passages...")
    for qid, query_text in queries_data:
        query_tokens = preprocess(query_text)
        if not query_tokens:
            continue
            
        q_cand_pids = candidates_map.get(qid, [])
        query_tf_counts = Counter(query_tokens)
        
        # TF-IDF Setup
        query_vec = {}
        q_norm_sq = 0
        for term, qf in query_tf_counts.items():
            if term in tfidf_idf:
                w = qf * tfidf_idf[term]
                query_vec[term] = w
                q_norm_sq += w ** 2
        q_norm = math.sqrt(q_norm_sq)
        
        # Scoring
        q_tfidf_scores = []
        q_bm25_scores = []
        
        for pid in q_cand_pids:
            # TF-IDF Cosine
            dot_product = 0
            for term, q_w in query_vec.items():
                if pid in inverted_index.get(term, {}):
                    d_w = inverted_index[term][pid] * tfidf_idf[term]
                    dot_product += q_w * d_w
            
            p_norm = passage_norms.get(pid, 0)
            tfidf_score = (dot_product / (q_norm * p_norm)) if (q_norm > 0 and p_norm > 0) else 0.0
            q_tfidf_scores.append((pid, tfidf_score))
            
            # BM25
            bm25_score = 0.0
            dl = passage_lengths.get(pid, 0)
            for term, qf in query_tf_counts.items():
                if term in inverted_index and pid in inverted_index[term]:
                    tf_d = inverted_index[term][pid]
                    term_bm25_idf = bm25_idf.get(term, 0)
                    
                    # TF component for document
                    tf_comp = (tf_d * (K1 + 1)) / (tf_d + K1 * (1 - B + B * dl / avg_dl))
                    # TF component for query
                    qf_comp = (qf * (K2 + 1)) / (qf + K2)
                    
                    bm25_score += term_bm25_idf * tf_comp * qf_comp
            q_bm25_scores.append((pid, bm25_score))
            
        # Rank and Store
        q_tfidf_scores.sort(key=lambda x: x[1], reverse=True)
        for pid, score in q_tfidf_scores[:100]:
            tfidf_results.append((qid, pid, score))
            
        q_bm25_scores.sort(key=lambda x: x[1], reverse=True)
        for pid, score in q_bm25_scores[:100]:
            bm25_results.append((qid, pid, score))
            
    # 5. Output
    print(f"Saving TF-IDF results to {TFIDF_OUTPUT}...")
    with open(TFIDF_OUTPUT, 'w', encoding='utf-8') as f:
        for qid, pid, score in tfidf_results:
            f.write(f"{qid},{pid},{score}\n")
            
    print(f"Saving BM25 results to {BM25_OUTPUT}...")
    with open(BM25_OUTPUT, 'w', encoding='utf-8') as f:
        for qid, pid, score in bm25_results:
            f.write(f"{qid},{pid},{score}\n")
            
    print(f"Done. TF-IDF rows: {len(tfidf_results)}, BM25 rows: {len(bm25_results)}")

if __name__ == "__main__":
    main()
