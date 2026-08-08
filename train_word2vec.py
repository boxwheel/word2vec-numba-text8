#!/usr/bin/env python3
"""
Word2Vec skip-gram with negative sampling, from scratch.
Implements the method from:
  Mikolov et al. (2013), "Efficient Estimation of Word Representations in Vector Space"
  Mikolov et al. (2013), "Distributed Representations of Words and Phrases and their Compositionality"

Uses Numba for CPU-accelerated training on a single box without a GPU.
"""

import argparse
import json
import math
import os
import random
import time
import zipfile
from collections import Counter

import numpy as np
from numba import njit, prange
from tqdm import tqdm


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_text8(path="text8"):
    """Load the text8 corpus as a list of tokens."""
    if path.endswith(".zip"):
        with zipfile.ZipFile(path) as zf:
            name = zf.namelist()[0]
            text = zf.read(name).decode("utf-8")
    else:
        with open(path) as f:
            text = f.read()
    return text.split()


# ---------------------------------------------------------------------------
# Vocabulary building
# ---------------------------------------------------------------------------

def build_vocab(tokens, min_count=5):
    """
    Build vocabulary from tokens.
    Returns word2id, id2word, word_counts, and filtered tokens (as ints).
    """
    counter = Counter(tokens)
    # Filter by min_count
    vocab = [w for w, c in counter.items() if c >= min_count]
    word2id = {w: i for i, w in enumerate(vocab)}
    id2word = {i: w for w, i in word2id.items()}
    word_counts = np.array([counter[w] for w in vocab], dtype=np.int64)
    # Convert tokens to ids, dropping OOV words
    token_ids = np.array(
        [word2id[t] for t in tokens if t in word2id], dtype=np.int32
    )
    return word2id, id2word, word_counts, token_ids


# ---------------------------------------------------------------------------
# Negative sampling noise distribution (unigram ^ 0.75)
# ---------------------------------------------------------------------------

def build_noise_distribution(word_counts):
    """Build the negative sampling noise distribution: p(w) ∝ count(w)^0.75."""
    freqs = word_counts.astype(np.float64) ** 0.75
    freqs /= freqs.sum()
    return freqs


# ---------------------------------------------------------------------------
# Subsampling table
# ---------------------------------------------------------------------------

def build_subsample_probs(word_counts, threshold=1e-5):
    """
    Compute subsampling probability for each word.
    P(drop) = 1 - sqrt(threshold / freq) for words above the threshold.
    """
    total = word_counts.sum()
    freqs = word_counts.astype(np.float64) / total
    drop_probs = np.maximum(0.0, 1.0 - np.sqrt(threshold / freqs))
    return drop_probs


# ---------------------------------------------------------------------------
# Training — Numba-accelerated core
# ---------------------------------------------------------------------------

@njit(nogil=True, fastmath=True, cache=True)
def _train_sg_neg_epoch(
    token_ids,
    word_counts,
    noise_pow,
    W_in,
    W_out,
    lr_start,
    lr_end,
    window,
    neg_samples,
    subsample_threshold,
    seed,
):
    """
    One epoch of skip-gram negative sampling.
    Updates W_in and W_out in-place.

    Parameters
    ----------
    token_ids: int32[n_tokens] — sentence-concatenated token IDs
    word_counts: int64[vocab_size]
    noise_pow: float64[vocab_size] — unigram^0.75 distribution (unnormalized OK, but should sum~1)
    W_in: float32[vocab_size, dim]
    W_out: float32[vocab_size, dim]
    lr_start, lr_end: linear LR schedule
    window: int
    neg_samples: int
    subsample_threshold: float — the threshold t (e.g., 1e-5)
    seed: int
    """
    vocab_size, dim = W_in.shape
    n_tokens = len(token_ids)
    total = word_counts.sum()

    # Build subsampling drop probabilities
    freqs = word_counts / total
    drop_probs = np.maximum(np.float64(0.0), 1.0 - np.sqrt(subsample_threshold / freqs))
    # threshold so we know which words are frequent enough to subsample at all
    # Pre-computed noise cumulative distribution for fast sampling
    noise_cumsum = np.cumsum(noise_pow)

    rng = np.random.RandomState(seed)

    # For each position in the corpus
    for pos in range(n_tokens):
        word = token_ids[pos]
        # Subsampling: skip frequent words probabilistically
        if drop_probs[word] > 0.0 and rng.random_sample() < drop_probs[word]:
            continue

        # Linear learning rate decay
        lr = lr_start + (lr_end - lr_start) * (pos / n_tokens)

        # Determine the dynamic window
        dyn_window = rng.randint(1, window + 1)

        # Context window around the word
        start = max(0, pos - dyn_window)
        end = min(n_tokens, pos + dyn_window + 1)

        for ctx_pos in range(start, end):
            if ctx_pos == pos:
                continue
            ctx_word = token_ids[ctx_pos]

            # --- Positive sample (ctx_word) ---
            # Compute dot product: W_in[word] · W_out[ctx_word]
            dot = np.float32(0.0)
            for d in range(dim):
                dot += W_in[word, d] * W_out[ctx_word, d]
            score = np.float32(1.0) / (np.float32(1.0) + np.exp(-dot))

            # Gradient for positive: (label - score) = (1 - score)
            g_pos = np.float32(1.0) - score
            g_pos_lr = g_pos * lr

            # Update W_in[word] and W_out[ctx_word]
            for d in range(dim):
                w_in_grad = g_pos_lr * W_out[ctx_word, d]
                w_out_grad = g_pos_lr * W_in[word, d]
                W_in[word, d] += w_in_grad
                W_out[ctx_word, d] += w_out_grad

            # --- Negative samples ---
            for _ in range(neg_samples):
                # Sample a negative word from noise distribution
                r = rng.random_sample()
                neg_word = 0
                # Linear scan of cumsum — O(V) but V is ~100k
                # This is a bottleneck; we'll use alias sampling in production
                for j in range(vocab_size):
                    if noise_cumsum[j] >= r:
                        neg_word = j
                        break

                if neg_word == ctx_word:
                    continue  # skip if it collides with the positive context

                dot_neg = np.float32(0.0)
                for d in range(dim):
                    dot_neg += W_in[word, d] * W_out[neg_word, d]
                score_neg = np.float32(1.0) / (np.float32(1.0) + np.exp(-dot_neg))

                # Gradient for negative: (0 - score_neg) = -score_neg
                g_neg = -score_neg
                g_neg_lr = g_neg * lr

                for d in range(dim):
                    w_in_grad = g_neg_lr * W_out[neg_word, d]
                    w_out_grad = g_neg_lr * W_in[word, d]
                    W_in[word, d] += w_in_grad
                    W_out[neg_word, d] += w_out_grad


@njit(nogil=True, inline='always')
def _binary_search_cumsum(noise_cumsum, r):
    """Binary search on cumsum: find first index where cumsum >= r."""
    lo = 0
    hi = len(noise_cumsum) - 1
    while lo < hi:
        mid = (lo + hi) // 2
        if noise_cumsum[mid] < r:
            lo = mid + 1
        else:
            hi = mid
    return lo


@njit(nogil=True)
def _train_sg_neg_epoch_v2(
    token_ids,
    word_counts,
    noise_cumsum,
    W_in,
    W_out,
    lr_start,
    lr_end,
    window,
    neg_samples,
    subsample_threshold,
    seed,
):
    """
    Optimized skip-gram epoch: inlines binary search, clips dot products.
    Correct gradient: for both positive and negative samples, use the
    original (pre-update) w_in[d] to compute both gradient contributions.
    """
    vocab_size, dim = W_in.shape
    n_tokens = len(token_ids)
    MAX_DOT = np.float32(15.0)   # exp(15) ≈ 3.3e6, safe for float32
    MIN_DOT = np.float32(-15.0)

    total = np.float64(word_counts.sum())
    freqs = word_counts.astype(np.float64) / total
    drop_probs = np.maximum(np.float64(0.0), 1.0 - np.sqrt(subsample_threshold / freqs))

    np.random.seed(seed)

    for pos in range(n_tokens):
        word = token_ids[pos]
        if drop_probs[word] > np.float64(0.0) and np.random.random_sample() < drop_probs[word]:
            continue

        lr = lr_start + (lr_end - lr_start) * (np.float64(pos) / np.float64(n_tokens))
        lr_f32 = np.float32(lr)
        dyn_window = np.random.randint(1, window + 1)
        start = max(0, pos - dyn_window)
        end = min(n_tokens, pos + dyn_window + 1)

        w_in_word = W_in[word]

        for ctx_pos in range(start, end):
            if ctx_pos == pos:
                continue
            ctx_word = token_ids[ctx_pos]
            w_out_ctx = W_out[ctx_word]

            # --- Positive sample ---
            dot = np.float32(0.0)
            for d in range(dim):
                dot += w_in_word[d] * w_out_ctx[d]
            if dot > MAX_DOT:
                dot = MAX_DOT
            elif dot < MIN_DOT:
                dot = MIN_DOT
            score = np.float32(1.0) / (np.float32(1.0) + np.exp(-dot))
            g = (np.float32(1.0) - score) * lr_f32
            for d in range(dim):
                w_in_old = w_in_word[d]
                w_out_old = w_out_ctx[d]
                w_in_word[d] = w_in_old + g * w_out_old
                w_out_ctx[d] = w_out_old + g * w_in_old

            # --- Negative samples ---
            for _ in range(neg_samples):
                r = np.random.random_sample()
                lo = 0
                hi = vocab_size - 1
                while lo < hi:
                    mid = (lo + hi) // 2
                    if noise_cumsum[mid] < r:
                        lo = mid + 1
                    else:
                        hi = mid
                neg_word = lo
                if neg_word == ctx_word:
                    continue

                w_out_neg = W_out[neg_word]
                dot_neg = np.float32(0.0)
                for d in range(dim):
                    dot_neg += w_in_word[d] * w_out_neg[d]
                if dot_neg > MAX_DOT:
                    dot_neg = MAX_DOT
                elif dot_neg < MIN_DOT:
                    dot_neg = MIN_DOT
                score_neg = np.float32(1.0) / (np.float32(1.0) + np.exp(-dot_neg))
                g_neg = (-score_neg) * lr_f32
                for d in range(dim):
                    w_in_old = w_in_word[d]
                    w_out_neg_old = w_out_neg[d]
                    w_in_word[d] = w_in_old + g_neg * w_out_neg_old
                    w_out_neg[d] = w_out_neg_old + g_neg * w_in_old


# ---------------------------------------------------------------------------
# Training — high-level driver
# ---------------------------------------------------------------------------

def train(
    token_ids,
    word_counts,
    dim=100,
    window=5,
    neg_samples=5,
    subsample_threshold=1e-5,
    lr=0.025,
    epochs=3,
    seed=42,
):
    """
    Train word2vec skip-gram with negative sampling.
    """
    vocab_size = len(word_counts)
    n_tokens = len(token_ids)

    print(f"Vocabulary size: {vocab_size}")
    print(f"Corpus tokens (after min_count filter): {n_tokens:,}")
    print(f"Training with dim={dim}, window={window}, neg={neg_samples}, "
          f"epochs={epochs}, lr={lr}, subsample_t={subsample_threshold}, seed={seed}")

    # Initialize weights: small random values
    rng = np.random.RandomState(seed)
    W_in = rng.randn(vocab_size, dim).astype(np.float32) * 0.01
    W_out = rng.randn(vocab_size, dim).astype(np.float32) * 0.01

    # Noise distribution
    noise = build_noise_distribution(word_counts)
    noise_cumsum = np.cumsum(noise)

    t0 = time.time()

    for epoch in range(epochs):
        lr_start = lr * (1.0 - epoch / epochs)
        lr_end = lr_start * 0.01
        epoch_seed = seed + epoch * 1000

        print(f"Epoch {epoch+1}/{epochs}: lr {lr_start:.6f} → {lr_end:.6f}")

        _train_sg_neg_epoch_v2(
            token_ids,
            word_counts,
            noise_cumsum,
            W_in,
            W_out,
            lr_start,
            lr_end,
            window,
            neg_samples,
            subsample_threshold,
            epoch_seed,
        )

        elapsed = time.time() - t0
        print(f"  elapsed: {elapsed:.1f}s")

    training_time = time.time() - t0
    print(f"Total training time: {training_time:.1f}s")

    # Combine W_in and W_out — common practice that often improves results
    vectors = W_in + W_out
    return vectors, W_out, training_time


# ---------------------------------------------------------------------------
# Evaluation: word analogies
# ---------------------------------------------------------------------------

def load_analogies(path):
    """Parse questions-words.txt into sections and question tuples."""
    sections = {}
    current_section = None
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line.startswith(":"):
                current_section = line[1:].strip()
                sections[current_section] = []
            else:
                parts = line.split()
                if len(parts) == 4:
                    sections[current_section].append(
                        (parts[0].lower(), parts[1].lower(),
                         parts[2].lower(), parts[3].lower())
                    )
    return sections


def evaluate_analogies(vectors, word2id, id2word, sections, dim):
    """
    Evaluate word analogies using 3CosAdd: argmax cos(v_b - v_a + v_c, v_d).
    Exclude a, b, c from candidates.
    Returns total correct, total asked, per-section stats, and skip count.
    """
    # Normalize all vectors
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    vectors_norm = vectors / norms

    # Precompute all-vs-all similarity? No, we'll do it per query (vocab ~100k, dim ~100)
    # For efficiency, we can compute the query and do a single matrix multiply
    # query_vec: (1, dim), dot with (vocab, dim).T → (1, vocab)

    semantic_sections = {
        "capital-common-countries", "capital-world", "currency",
        "city-in-state", "family", "gram1-adjective-to-adverb",
        "gram2-opposite", "gram3-comparative", "gram4-superlative",
        "gram5-present-participle", "gram6-nationality-adjective",
        "gram7-past-tense", "gram8-plural", "gram9-plural-verbs",
    }
    # Semantic sections are the first 5 in the standard file
    semantic_set = {
        "capital-common-countries", "capital-world", "currency",
        "city-in-state", "family",
    }

    total_correct = 0
    total_asked = 0
    total_skipped = 0
    section_results = {}

    for section_name, questions in sections.items():
        correct = 0
        asked = 0
        skipped = 0

        for a, b, c, d_true in questions:
            # Check all words are in vocabulary
            if a not in word2id or b not in word2id or c not in word2id or d_true not in word2id:
                skipped += 1
                continue

            id_a = word2id[a]
            id_b = word2id[b]
            id_c = word2id[c]
            id_d_true = word2id[d_true]

            # Compute query: v_b - v_a + v_c
            query = vectors_norm[id_b] - vectors_norm[id_a] + vectors_norm[id_c]

            # Dot product with all words
            scores = np.dot(vectors_norm, query)

            # Exclude a, b, c
            scores[id_a] = -np.inf
            scores[id_b] = -np.inf
            scores[id_c] = -np.inf

            pred_id = np.argmax(scores)
            asked += 1
            if pred_id == id_d_true:
                correct += 1

        if asked > 0:
            section_results[section_name] = {
                "correct": correct,
                "asked": asked,
                "skipped": skipped,
                "accuracy": correct / asked,
            }
            total_correct += correct
            total_asked += asked
            total_skipped += skipped

    # Separate semantic and syntactic
    semantic_correct = sum(
        section_results[s]["correct"]
        for s in section_results if s in semantic_set
    )
    semantic_asked = sum(
        section_results[s]["asked"]
        for s in section_results if s in semantic_set
    )
    syntactic_correct = total_correct - semantic_correct
    syntactic_asked = total_asked - semantic_asked

    return {
        "total": {
            "correct": total_correct,
            "asked": total_asked,
            "skipped": total_skipped,
            "accuracy": total_correct / total_asked if total_asked > 0 else 0.0,
        },
        "semantic": {
            "correct": semantic_correct,
            "asked": semantic_asked,
            "accuracy": semantic_correct / semantic_asked if semantic_asked > 0 else 0.0,
        },
        "syntactic": {
            "correct": syntactic_correct,
            "asked": syntactic_asked,
            "accuracy": syntactic_correct / syntactic_asked if syntactic_asked > 0 else 0.0,
        },
        "sections": section_results,
    }


# ---------------------------------------------------------------------------
# Save vectors in word2vec text format
# ---------------------------------------------------------------------------

def save_vectors(path, vectors, id2word):
    """Save vectors in word2vec text format."""
    vocab_size, dim = vectors.shape
    with open(path, "w") as f:
        f.write(f"{vocab_size} {dim}\n")
        for i in range(vocab_size):
            word = id2word[i]
            vec_str = " ".join(f"{v:.6f}" for v in vectors[i])
            f.write(f"{word} {vec_str}\n")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Train word2vec skip-gram on text8")
    parser.add_argument("--text8", default="text8")
    parser.add_argument("--questions", default="questions-words.txt")
    parser.add_argument("--dim", type=int, default=100)
    parser.add_argument("--window", type=int, default=5)
    parser.add_argument("--neg", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=0.025)
    parser.add_argument("--subsample", type=float, default=1e-5)
    parser.add_argument("--min-count", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-vectors", default="artifacts/vectors.txt")
    parser.add_argument("--output-results", default="artifacts/results.json")
    parser.add_argument("--quick", action="store_true",
                        help="Quick test with tiny settings")
    args = parser.parse_args()

    if args.quick:
        args.dim = 50
        args.epochs = 1
        args.window = 2
        args.neg = 2
        print("QUICK MODE — tiny model for testing")

    # Load data
    print("Loading text8...")
    tokens = load_text8(args.text8)
    print(f"Raw tokens: {len(tokens):,}")

    # Build vocabulary
    print("Building vocabulary...")
    word2id, id2word, word_counts, token_ids = build_vocab(tokens, args.min_count)

    # Train
    vectors, W_out, training_time = train(
        token_ids,
        word_counts,
        dim=args.dim,
        window=args.window,
        neg_samples=args.neg,
        subsample_threshold=args.subsample,
        lr=args.lr,
        epochs=args.epochs,
        seed=args.seed,
    )

    # We use W_in as the final word vectors (standard choice)
    # Some use W_in + W_out; we use W_in for simplicity

    # Evaluate
    print("\nEvaluating analogies...")
    sections = load_analogies(args.questions)
    results = evaluate_analogies(vectors, word2id, id2word, sections, args.dim)

    print(f"\nTotal accuracy: {results['total']['accuracy']:.4f} "
          f"({results['total']['correct']}/{results['total']['asked']})")
    print(f"  Skipped: {results['total']['skipped']}")
    print(f"Semantic: {results['semantic']['accuracy']:.4f} "
          f"({results['semantic']['correct']}/{results['semantic']['asked']})")
    print(f"Syntactic: {results['syntactic']['accuracy']:.4f} "
          f"({results['syntactic']['correct']}/{results['syntactic']['asked']})")

    # Save vectors
    os.makedirs("artifacts", exist_ok=True)
    save_vectors(args.output_vectors, vectors, id2word)
    print(f"\nVectors saved to {args.output_vectors}")

    # Save results
    results_json = {
        "hyperparameters": {
            "dim": args.dim,
            "window": args.window,
            "negative_samples": args.neg,
            "epochs": args.epochs,
            "subsampling_threshold": args.subsample,
            "learning_rate": args.lr,
            "min_count": args.min_count,
            "seed": args.seed,
            "training_time_seconds": round(training_time, 1),
        },
        "vocabulary_size": len(word2id),
        "corpus_tokens_after_filter": int(len(token_ids)),
        "accuracy": results["total"]["accuracy"],
        "semantic_accuracy": results["semantic"]["accuracy"],
        "syntactic_accuracy": results["syntactic"]["accuracy"],
        "total_correct": results["total"]["correct"],
        "total_asked": results["total"]["asked"],
        "total_skipped": results["total"]["skipped"],
        "section_details": results["sections"],
    }
    with open(args.output_results, "w") as f:
        json.dump(results_json, f, indent=2)
    print(f"Results saved to {args.output_results}")


if __name__ == "__main__":
    main()