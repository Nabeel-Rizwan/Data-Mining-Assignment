import csv
import re
import pickle
import ssl
import nltk
from collections import defaultdict, Counter

# Configuration
INPUT_FILE = "candidate-passages-top1000.tsv"
PICKLE_FILE = "inverted_index.pkl"

# Ensure NLTK stopwords corpus is available (consistent with task1/3/4)
try:
    _create_unverified_https_context = ssl._create_unverified_context
except AttributeError:
    pass
else:
    ssl._create_default_https_context = _create_unverified_https_context

try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords', quiet=True)

STOP_WORDS = set(nltk.corpus.stopwords.words('english'))


# Preprocessing (consistent with task1/3/4)
def preprocess(text):
    text= text.lower()
    tokens= re.findall(r'[a-z]+', text)
    tokens= [t for t in tokens if t not in STOP_WORDS]
    return tokens


# Load unique passages
def load_passages(filepath):

    print("Loading passages...")

    passages = {}

    with open(filepath, "r", encoding="utf8") as f:

        reader = csv.reader(f, delimiter="\t", quoting=csv.QUOTE_NONE)

        for row in reader:

            if len(row) < 4:
                continue

            pid = row[1]
            passage = row[3]

            if pid not in passages:
                passages[pid] = passage

    print("Unique passages:", len(passages))

    return passages


# Build inverted index
def build_inverted_index(passages):

    print("Building inverted index...")

    inverted_index = defaultdict(dict)
    doc_lengths = {}
    collection_freq = Counter()

    total_tokens = 0

    for pid, passage in passages.items():
        tokens = preprocess(passage)
        doc_lengths[pid] = len(tokens)
        total_tokens += len(tokens)
        term_counts = Counter(tokens)
        for term, freq in term_counts.items():

            inverted_index[term][pid] = freq

            collection_freq[term] += freq

    num_docs = len(passages)
    avg_doc_length = total_tokens / num_docs
    vocab_size = len(inverted_index)

    print("Vocabulary size:", vocab_size)
    print("Average document length:", avg_doc_length)

    metadata = {
        "inverted_index": dict(inverted_index),
        "doc_lengths": doc_lengths,
        "collection_freq": dict(collection_freq),
        "num_docs": num_docs,
        "vocab_size": vocab_size,
        "avg_doc_length": avg_doc_length,
        "total_tokens": total_tokens
    }

    # metadata is the format uploaded to pickle file
    return metadata


# Save index
def save_index(metadata):
    print("Saving inverted index...")

    with open(PICKLE_FILE, "wb") as f:

        pickle.dump(metadata, f)

    print("Saved:", PICKLE_FILE)


# Main
def main():

    passages = load_passages(INPUT_FILE)

    metadata = build_inverted_index(passages)

    save_index(metadata)

    print("\nIndex built successfully.")
    print("Documents:", metadata["num_docs"])
    print("Vocabulary:", metadata["vocab_size"])


# Run
if __name__ == "__main__":
    main()