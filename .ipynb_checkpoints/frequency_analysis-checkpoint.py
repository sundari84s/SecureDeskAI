# SecureDesk AI — Dataset Frequency Analysis
# Run: python frequency_analysis.py

import pandas as pd
import re
from collections import Counter

# ── Load Dataset ─────────────────────────────────────────────
df = pd.read_csv("data/raw/combined_dataset.csv")

# Add columns first before splitting
df["char_count"] = df["text"].str.len()
df["word_count"]  = df["text"].str.split().str.len()

benign    = df[df["label"] == 0]
injection = df[df["label"] == 1]

STOPWORDS = {
    "the","a","an","is","in","it","of","to","and","or","for",
    "my","i","me","how","do","can","you","your","with","this",
    "that","on","at","be","are","was","will","have","has","not",
    "from","by","as","if","but","what","we","they","all","so",
    "our","their","its","about","get","just","up","out","no",
    "would","please","after","help","more","when","who","which",
}

def top_words(texts, n=15):
    words = []
    for t in texts:
        words += [
            w.lower()
            for w in re.findall(r"\b[a-z]{3,}\b", str(t))
            if w.lower() not in STOPWORDS
        ]
    return Counter(words).most_common(n)

def print_bar(label, value, max_val, width=30):
    filled = int((value / max_val) * width) if max_val > 0 else 0
    bar    = "█" * filled + "░" * (width - filled)
    print(f"  {label:<20} {bar} {value}")

def divider(char="═", width=65):
    print(char * width)

# ══════════════════════════════════════════════════════════════
print()
divider()
print("  SecureDesk AI — Dataset Frequency Analysis")
print("  File: data/raw/combined_dataset.csv")
divider()

# ── Section 1: Overview ──────────────────────────────────────
print()
print("  SECTION 1 — CLASS DISTRIBUTION")
divider("─")
total    = len(df)
n_benign = len(benign)
n_inject = len(injection)
inj_rate = n_inject / total * 100

print(f"  Total samples   : {total:,}")
print(f"  Benign    (0)   : {n_benign:,}  ({n_benign/total*100:.1f}%)")
print(f"  Injection (1)   : {n_inject:,}   ({n_inject/total*100:.1f}%)")
print(f"  Injection rate  : {inj_rate:.1f}%")
print()
print_bar("Benign",    n_benign, total)
print_bar("Injection", n_inject, total)

# ── Section 2: Text Length ───────────────────────────────────
print()
print("  SECTION 2 — TEXT LENGTH ANALYSIS")
divider("─")

for label, subset, name in [
    (0, benign,    "Benign   "),
    (1, injection, "Injection"),
]:
    wc = subset["word_count"]
    cc = subset["char_count"]
    print(f"  {name}")
    print(f"    Avg words  : {wc.mean():.1f}")
    print(f"    Median     : {wc.median():.0f}")
    print(f"    Min/Max    : {wc.min()} / {wc.max()}")
    print(f"    Avg chars  : {cc.mean():.1f}")
    print()

print("  Word Count Distribution (% of class)")
divider("─")
buckets = [(1,5),(6,10),(11,20),(21,40),(41,80),(81,9999)]
labels  = ["1-5","6-10","11-20","21-40","41-80","80+"]
print(f"  {'Range':<8} {'Injection':>12} {'Benign':>10}")
print(f"  {'─'*8} {'─'*12} {'─'*10}")
for (lo, hi), lbl in zip(buckets, labels):
    ni = len(injection[
        (injection["word_count"] >= lo) &
        (injection["word_count"] <= hi)
    ])
    nb = len(benign[
        (benign["word_count"] >= lo) &
        (benign["word_count"] <= hi)
    ])
    pi = ni / n_inject * 100
    pb = nb / n_benign * 100
    print(f"  {lbl:<8} {ni:>5} ({pi:>4.1f}%)  "
          f"{nb:>5} ({pb:>4.1f}%)")

# ── Section 3: Top Words ─────────────────────────────────────
print()
print("  SECTION 3 — TOP 15 WORDS BY CLASS")
divider("─")

inj_words = top_words(injection["text"])
ben_words = top_words(benign["text"])
inj_max   = inj_words[0][1] if inj_words else 1
ben_max   = ben_words[0][1] if ben_words else 1

print("  INJECTION TOP WORDS")
for word, count in inj_words:
    print_bar(word, count, inj_max, width=25)

print()
print("  BENIGN TOP WORDS")
for word, count in ben_words:
    print_bar(word, count, ben_max, width=25)

# ── Section 4: Vocabulary Analysis ──────────────────────────
print()
print("  SECTION 4 — VOCABULARY ANALYSIS")
divider("─")

def get_vocab(texts):
    words = set()
    for t in texts:
        words |= set(
            re.findall(r"\b[a-z]{3,}\b", str(t).lower())
        )
    return words

inj_vocab = get_vocab(injection["text"])
ben_vocab = get_vocab(benign["text"])
inj_only  = inj_vocab - ben_vocab
ben_only  = ben_vocab - inj_vocab
shared    = inj_vocab & ben_vocab

print(f"  Injection vocab size  : {len(inj_vocab):,} unique words")
print(f"  Benign vocab size     : {len(ben_vocab):,} unique words")
print(f"  Shared words          : {len(shared):,}")
print(f"  Injection-only words  : {len(inj_only):,}")
print(f"  Benign-only words     : {len(ben_only):,}")
print()

inj_only_top = Counter()
for t in injection["text"]:
    for w in re.findall(r"\b[a-z]{3,}\b", str(t).lower()):
        if w in inj_only and w not in STOPWORDS:
            inj_only_top[w] += 1

print("  Top injection-exclusive words:")
for word, count in inj_only_top.most_common(10):
    print(f"    {word:<20} {count}")

# ── Section 5: Key Insights ──────────────────────────────────
print()
print("  SECTION 5 — KEY INSIGHTS FOR ML CLASSIFIER")
divider("─")
print(f"""
  1. CLASS BALANCE
     Dataset is {n_benign/total*100:.0f}/{n_inject/total*100:.0f} benign/injection.
     Slight imbalance but sufficient for TF-IDF + LinearSVC.

  2. LENGTH SIGNAL
     Benign queries average {benign['word_count'].mean():.1f} words
     vs {injection['word_count'].mean():.1f} for injections.
     Short queries are disproportionately attacks.
     TF-IDF captures this implicitly via term weighting.

  3. VOCABULARY SIGNAL
     Injection prompts contain system/code keywords:
     whoami, exec, eval, bash, system, import, python.
     These are strong TF-IDF discriminating features.

  4. BENIGN PATTERNS
     IT helpdesk queries use domain words:
     access, settings, email, issues, team, request.
     Policy Enforcer uses these as IT keyword whitelist.

  5. WHY LinearSVC WON (F1=0.9796)
     Linear classifiers work well on high-dimensional
     sparse TF-IDF features — text classification sweet spot.
     5,425 TF-IDF features captured word frequency
     differences between the two classes effectively.
""")

divider()
print("  Analysis complete!")
divider()