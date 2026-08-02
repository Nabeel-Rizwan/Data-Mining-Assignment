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

LAPLACE_OUTPUT = 'laplace.csv'
LIDSTONE_OUTPUT = 'lidstone.csv'
DIRICHLET_OUTPUT = 'dirichlet.csv'

# Parameters
EPSILON = 0.1
MU = 50

# Preprocessing (same as Task 1, 2, 3)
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

def get_stats(idx):
    print("Loading collection statistics from metadata...")
    doc_lengths = idx['doc_lengths']
    collection_freqs = idx['collection_freq']
    vocab_size = idx['vocab_size']
    total_tokens = idx['total_tokens']
    
    print(f"  Vocabulary Size (|V|): {vocab_size}")
    print(f"  Total Tokens (T): {total_tokens}")
    
    return doc_lengths, collection_freqs, vocab_size, total_tokens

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
    doc_lengths, collection_freqs, vocab_size, total_tokens = get_stats(idx)
    queries_data = load_queries(QUERIES_FILE)
    candidates_map = load_candidates(CANDIDATES_FILE)
    
    # 2. Output Containers
    laplace_results = []
    lidstone_results = []
    dirichlet_results = []
    
    print("Calculating Query Likelihood scores...")
    for qid, query_text in queries_data:
        query_tokens = preprocess(query_text)
        if not query_tokens:
            continue
            
        q_cand_pids = candidates_map.get(qid, [])
        query_counts = Counter(query_tokens)
        
        for pid in q_cand_pids:
            dl = doc_lengths.get(pid, 0)
            
            log_p_laplace = 0.0
            log_p_lidstone = 0.0
            log_p_dirichlet = 0.0
            
            possible_dirichlet = True
            
            for term, count in query_counts.items():
                tf_d = inverted_index.get(term, {}).get(pid, 0)
                cf_w = collection_freqs.get(term, 0)
                
                # (a) Laplace Smoothing
                # P(w|d) = (tf + 1) / (dl + |V|)
                p_laplace = (tf_d + 1) / (dl + vocab_size)
                log_p_laplace += count * math.log(p_laplace)
                
                # (b) Lidstone Correction (epsilon = 0.1)
                # P(w|d) = (tf + epsilon) / (dl + epsilon * |V|)
                p_lidstone = (tf_d + EPSILON) / (dl + EPSILON * vocab_size)
                log_p_lidstone += count * math.log(p_lidstone)
                
                # (c) Dirichlet Smoothing (mu = 50)
                # P(w|d) = (tf + mu * (cf/T)) / (dl + mu)
                if possible_dirichlet:
                    p_collection = cf_w / total_tokens if total_tokens > 0 else 0
                    p_dirichlet = (tf_d + MU * p_collection) / (dl + MU)
                    
                    if p_dirichlet > 0:
                        log_p_dirichlet += count * math.log(p_dirichlet)
                    else:
                        possible_dirichlet = False
                        log_p_dirichlet = -float('inf')
            
            laplace_results.append((qid, pid, log_p_laplace))
            lidstone_results.append((qid, pid, log_p_lidstone))
            dirichlet_results.append((qid, pid, log_p_dirichlet))
            
        
    # Function to sort and limit
    def process_and_save(results, filename):
        print(f"Sorting and saving {filename}...")
        
        grouped = defaultdict(list)
        for qid, pid, score in results:
            grouped[qid].append((pid, score))
            
        row_count = 0
        with open(filename, 'w', encoding='utf-8') as f:
            for qid, _ in queries_data: # Maintain query order
                if qid in grouped:
                    q_scores = grouped[qid]
                    # Rank by score descending
                    q_scores.sort(key=lambda x: x[1], reverse=True)
                    # Take top 100
                    for pid, score in q_scores[:100]:
                        f.write(f"{qid},{pid},{score}\n")
                        row_count += 1
        return row_count

    # printing emperical evidence for reporting                    
    def print_empirical_evidence(laplace_res, lidstone_res, dirichlet_res):
        print("\n")
        print("EMPIRICAL EVIDENCE FOR REPORT")
        print("\n")
        
        # 1. Average Score Spreads
        def get_avg_spread(results):
            grouped = defaultdict(list)
            for qid, pid, score in results:
                if score != float('-inf'):
                    grouped[qid].append(score)
            spreads = []
            for qid, scores in grouped.items():
                if len(scores) >= 2:
                    scores.sort(reverse=True)
                    spreads.append(scores[0] - scores[-1])
            return sum(spreads) / len(spreads) if spreads else 0
            
        print("1. Average Score Spread (Top to Bottom per query):")
        print(f"Laplace:   {get_avg_spread(laplace_res):.4f}")
        print(f"Lidstone:  {get_avg_spread(lidstone_res):.4f}")
        print(f"Dirichlet: {get_avg_spread(dirichlet_res):.4f}")
        
        # 2. Example Query Difference
        target_qid = '130510' # "definition declaratory judgment"
        print(f"\n2. Top-1 agreement for query 'definition declaratory judgment' (qid: {target_qid}):")
        def get_top1(results, t_qid):
            scores = [(pid, score) for qid, pid, score in results if qid == t_qid]
            scores.sort(key=lambda x: x[1], reverse=True)
            return scores[0] if scores else ("None", 0)
            
        lap_pid = get_top1(laplace_res, target_qid)[0]
        lid_pid = get_top1(lidstone_res, target_qid)[0]
        dir_pid = get_top1(dirichlet_res, target_qid)[0]
        
        query_text = ""
        passage_texts = {}
        with open(CANDIDATES_FILE, 'r', encoding='utf-8') as f:
            import csv
            reader = csv.reader(f, delimiter='\t', quoting=csv.QUOTE_NONE)
            target_pids = {lap_pid, lid_pid, dir_pid}
            for row in reader:
                if len(row) >= 4 and row[0] == target_qid:
                    if not query_text:
                        query_text = row[2]
                    if row[1] in target_pids:
                        passage_texts[row[1]] = row[3]
                        
        print(f"Query text: \"{query_text}\"")
        print(f"\nLaplace rank 1:   PID {lap_pid}")
        print(f"Passage text: \"{passage_texts.get(lap_pid, '')}\"")
        print(f"\nLidstone rank 1:  PID {lid_pid}")
        print(f"Passage text: \"{passage_texts.get(lid_pid, '')}\"")
        print(f"\nDirichlet rank 1: PID {dir_pid}")
        print(f"Passage text: \"{passage_texts.get(dir_pid, '')}\"")
        

    print_empirical_evidence(laplace_results, lidstone_results, dirichlet_results)
    
    lap_rows = process_and_save(laplace_results, LAPLACE_OUTPUT)
    lid_rows = process_and_save(lidstone_results, LIDSTONE_OUTPUT)
    dir_rows = process_and_save(dirichlet_results, DIRICHLET_OUTPUT)

    print(f"\nDone. Laplace rows: {lap_rows}, Lidstone rows: {lid_rows}, Dirichlet rows: {dir_rows}\n")

if __name__ == "__main__":
    main()
