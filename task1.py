import re
import math
import collections
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import nltk
import ssl

# Configuration
INPUT_FILE = 'passage-collection.txt'

# Ensure NLTK stopwords corpus is available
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


# 1. Loading and Pre-processing
def load_and_preprocess(filepath):
    """
    Pre-processing choices (justified in the report):
      - Lower-casing: merges 'The'/'the' into one term.
      - Regex tokenisation with r'[a-z]+': extracts only alphabetic
        sequences, discarding digits, punctuation, and special characters
        which do not carry meaningful linguistic frequency information and
        would add noise to the Zipfian analysis.
      - Stop-words are preserved in this first pass.
    """
    print(f"Loading {filepath} ...")
    with open(filepath, 'r', encoding='utf-8') as f:
        text = f.read()

    text= text.lower()
    tokens= re.findall(r'[a-z]+', text)
    print(f" -> {len(tokens):,} tokens extracted.")
    return tokens


# 2. Frequency statistics
def get_stats(tokens):
    counts= collections.Counter(tokens)
    vocab_size= len(counts)
    total_tokens= len(tokens)

    sorted_counts= counts.most_common()
    ranks= list(range(1, vocab_size + 1))
    freqs= [count for _, count in sorted_counts]
    probs= [f / total_tokens for f in freqs]

    return ranks, freqs, probs, vocab_size, sorted_counts


# vectorised with numpy
def calculate_zipf_theoretical(ranks, s=1.0):
    """
    Zipf's law (Eq. 1):  f(k; s, N) = k^{-s} / sum_{i=1}^{N} i^{-s}
    With s = 1 this reduces to  f(k) = (1/k) / H_N
    where H_N is the N-th generalised harmonic number.
    """
    r= np.array(ranks, dtype=np.float64)
    harmonic_number= np.sum(r ** (-s))
    theoretical_probs= (r ** (-s)) / harmonic_number
    return theoretical_probs.tolist()


def fit_zipf_exponent(ranks, probs):
    """
    Fit the exponent s via OLS on the log-log transform:
        log f(k) = -s * log(k) + log(C)
    Returns s_hat, intercept, and R-squared.
    """
    log_ranks= np.log(np.array(ranks, dtype=np.float64))
    log_probs= np.log(np.array(probs,  dtype=np.float64))
    A= np.vstack([log_ranks, np.ones(len(log_ranks))]).T
    result= np.linalg.lstsq(A, log_probs, rcond=None)
    slope, intercept = result[0]
    s_hat= -slope
    ss_res= np.sum((log_probs - (slope * log_ranks + intercept)) ** 2)
    ss_tot= np.sum((log_probs - np.mean(log_probs)) ** 2)
    r_squared= 1.0 - ss_res / ss_tot
    return s_hat, intercept, r_squared


def quantify_difference(p_empirical, p_theoretical):
    p_emp= np.array(p_empirical,   dtype=np.float64)
    p_theo= np.array(p_theoretical, dtype=np.float64)
    kl_div= np.sum(p_emp * np.log(p_emp / p_theo))
    sse= np.sum((p_emp - p_theo) ** 2)
    mae= np.mean(np.abs(p_emp - p_theo))
    mse= np.mean((p_emp - p_theo) ** 2)
    return kl_div, sse, mae, mse


def plot_fig1(ranks, probs):
    plt.figure(figsize=(10, 6))
    plt.plot(ranks, probs, marker='o', linestyle='-', markersize=3)
    plt.title('Figure 1: Probability vs Rank')
    plt.xlabel('Frequency Ranking')
    plt.ylabel('Probability of Occurrence')
    plt.tight_layout()
    plt.savefig('figure1.pdf', format='pdf', dpi=300)
    plt.close()


def plot_fig2(ranks, probs, theoretical_probs, s_hat, intercept):
    """Log-log plot: empirical, theoretical Zipf (s=1), and best-fit line."""
    fitted = np.exp(intercept) * np.array(ranks, dtype=np.float64) ** (-s_hat)

    plt.figure(figsize=(10, 6))
    plt.loglog(ranks, probs, marker='o', linestyle='-', markersize=1, label='Empirical')
    plt.loglog(ranks, theoretical_probs, marker='o', linestyle='-', markersize=1, label='Theoretical Zipf (s = 1)')
    plt.loglog(ranks, fitted, marker='o', linestyle='-', markersize=1, label=f'Best-fit (s = {s_hat:.4f})')
    plt.title('Figure 2: Log-Log Plot of Probability vs Rank')
    plt.xlabel('Rank (log scale)')
    plt.ylabel('Probability (log scale)')
    plt.legend()
    plt.tight_layout()
    plt.savefig('figure2.pdf', format='pdf', dpi=300)
    plt.close()


def plot_fig3(ranks_full, probs_full, ranks_no_stop, probs_no_stop, theoretical_probs_full):
    plt.figure(figsize=(10, 6))
    plt.loglog(ranks_full, probs_full, marker='o', linestyle='-', markersize=1, label='Empirical (With Stop Words)')
    plt.loglog(ranks_no_stop, probs_no_stop, marker='o', linestyle='-', markersize=1, label='Empirical (Without Stop Words)')
    plt.loglog(ranks_full, theoretical_probs_full, marker='o', linestyle='-', markersize=1, label='Theoretical Zipf (s = 1)')
    plt.title('Figure 3: Effect of Stop Word Removal (Log-Log)')
    plt.xlabel('Rank (log scale)')
    plt.ylabel('Probability (log scale)')
    plt.legend()
    plt.tight_layout()
    plt.savefig('figure3.pdf', format='pdf', dpi=300)
    plt.close()


def main():
    # 1. Load and preprocess
    tokens = load_and_preprocess(INPUT_FILE)

    # 2. Stats (with stop words)
    ranks, freqs, probs, vocab_size, sorted_counts = get_stats(tokens)
    print(f"\n  Vocabulary size WITHOUT removal of stop words: {vocab_size:,}")

    # 3. Zipf comparison (s = 1)
    theoretical_probs = calculate_zipf_theoretical(ranks, s=1.0)

    # Metrics now printed so results in report tables 1 & 2 can be verified
    kl_w, sse_w, mae_w, mse_w = quantify_difference(probs, theoretical_probs)
    print(f"\n Quantification BEFORE stop-word removal")
    print(f"KL Divergence: {kl_w:.4e}")
    print(f"SSE: {sse_w:.4e}")
    print(f"MAE: {mae_w:.4e}")
    print(f"MSE: {mse_w:.4e}")

    # 3b. Best-fit exponent
    s_hat, intercept, r_sq = fit_zipf_exponent(ranks, probs)
    print(f"OLS exponent: s = {s_hat:.4f}  (R² = {r_sq:.6f})")

    # 4. Plots (with stop words)
    plot_fig1(ranks, probs)
    plot_fig2(ranks, probs, theoretical_probs, s_hat, intercept)

    # 5. Remove stop words
    tokens_no_stop = [t for t in tokens if t not in STOP_WORDS]
    ranks_no, freqs_no, probs_no, vocab_no, sorted_counts_no = get_stats(tokens_no_stop)
    print(f"\n  Vocabulary size WITH removal of stop words: {vocab_no:,}")

    # 6. Zipf comparison (no stop words)
    theoretical_probs_no = calculate_zipf_theoretical(ranks_no, s=1.0)

    kl_ns, sse_ns, mae_ns, mse_ns = quantify_difference(probs_no, theoretical_probs_no)
    print(f"\n  Quantification AFTER stop-word removal")
    print(f"KL Divergence: {kl_ns:.4e}")
    print(f"SSE: {sse_ns:.4e}")
    print(f"MAE: {mae_ns:.4e}")
    print(f"MSE: {mse_ns:.4e}")

    s_hat_no, intercept_no, r_sq_no = fit_zipf_exponent(ranks_no, probs_no)
    print(f"OLS exponent: s = {s_hat_no:.4f}  (R² = {r_sq_no:.6f})")

    plot_fig3(ranks, probs, ranks_no, probs_no, theoretical_probs)

 
    print(f"\n Extra statistics for D1 Zipf justification")

    # Top-10 and bottom-10 terms
    print("Top-10 terms:")
    for word, count in sorted_counts[:10]:
        print(f"rank {sorted_counts.index((word, count))+1:>5}  '{word}'  freq={count:,}")

    print("Bottom-10 terms (sample of long tail):")
    for word, count in sorted_counts[-10:]:
        print(f" rank {vocab_size - 9 + sorted_counts[-10:].index((word, count)):>5}  '{word}'  freq={count:,}")

    # Percentage of corpus covered by top-10 terms
    top10_coverage = sum(freqs[:10]) / sum(freqs) * 100
    print(f"\n  Top-10 terms account for {top10_coverage:.2f}% of all tokens")


if __name__ == "__main__":
    main()