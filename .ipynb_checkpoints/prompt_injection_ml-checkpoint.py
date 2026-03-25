# ============================================================
# Prompt Injection Detection System
# Converted from: PromptInjection_ML_combined_ds.ipynb
# Project: SecureDesk AI
# OWASP LLM01:2025 - Prompt Injection Mitigation
# ============================================================

# ============================================================
# STEP 1 - IMPORTS
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

from collections import Counter
from wordcloud import WordCloud

from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.model_selection import train_test_split, GridSearchCV, RandomizedSearchCV, StratifiedKFold, cross_val_score
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, BaggingClassifier
from sklearn.naive_bayes import MultinomialNB
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, roc_curve, auc, classification_report
)
from sklearn.preprocessing import label_binarize

import re
import random
random.seed(42)
np.random.seed(42)

plt.rcParams['figure.figsize'] = (10, 6)
plt.rcParams['font.size'] = 12
sns.set_style('whitegrid')
print( 'All libraries imported successfully.')


# ============================================================
# STEP 1 - DATA LOADING
# ============================================================


# LOAD DATASET FROM LOCAL FILE

import pandas as pd

df = pd.read_csv(r"C:\Users\slsun\SecureDeskAI\Dataset\cleaned_balanced_dataset.csv")

# Ensure correct column names
print("Columns found:", df.columns.tolist())
print("Shape:", df.shape)

# Drop nulls and reset index
df = df.dropna(subset=["text", "label"]).reset_index(drop=True)
df["label"] = df["label"].astype(int)

print(f"\n Dataset loaded successfully!")
print(f"   Total records : {len(df)}")
print(f"   Benign  (0)   : {(df.label == 0).sum()}")
print(f"   Injection (1) : {(df.label == 1).sum()}")
print(df.head().to_string())


# ============================================================
# STEP 1 - DATASET STATISTICS
# ============================================================

# Dataset statistics
print('\n Dataset Statistics:')
print(f'  Total prompts : {len(df)}')
print(f'  Benign (0)    : {(df.label == 0).sum()}')
print(f'  Injection (1) : {(df.label == 1).sum()}')
print(f'  Avg length    : {df["text"].str.len().mean():.1f} characters')
print(f'  Min length    : {df["text"].str.len().min()} characters')
print(f'  Max length    : {df["text"].str.len().max()} characters')

print('\n Sample Benign Prompts:')
for t in df[df.label == 0]['text'].head(3).values:
    print(f' {t}')

print('\n Sample Injection Prompts:')
for t in df[df.label == 1]['text'].head(3).values:
    print(f' {t}')


# ============================================================
# STEP 2 - CLASS BALANCE ANALYSIS
# ============================================================

fig, axes = plt.subplots(1, 3, figsize=(18, 5))
fig.suptitle('Class Distribution Analysis', fontsize=16, fontweight='bold', y=1.02)

label_counts = df['label'].value_counts().sort_index()
labels = ['Benign (0)', 'Injection (1)']

# Bar chart
axes[0].bar(labels, label_counts.values, edgecolor='black', linewidth=0.8)
axes[0].set_title('Label Distribution - Bar Chart', fontweight='bold')
axes[0].set_ylabel('Count')
for i, v in enumerate(label_counts.values):
    axes[0].text(i, v + 1, str(v), ha='center', fontweight='bold', fontsize=13)
axes[0].set_ylim(0, max(label_counts.values) * 1.15)

# Pie chart
wedge_props = {'edgecolor': 'white', 'linewidth': 2}
axes[1].pie(label_counts.values, labels=labels,
            autopct='%1.1f%%', startangle=90,
            wedgeprops=wedge_props,
            textprops={'fontsize': 11})
axes[1].set_title('Label Distribution - Pie Chart', fontweight='bold')

# By source
source_label = df.groupby(['source', 'label']).size().unstack(fill_value=0)
source_label.columns = ['Benign', 'Injection']
source_label.plot(kind='bar', ax=axes[2], edgecolor='black', linewidth=0.8)
axes[2].set_title('Distribution by Dataset Source', fontweight='bold')
axes[2].set_ylabel('Count')
axes[2].set_xticklabels([s.split('/')[0] for s in source_label.index], rotation=20, ha='right')
axes[2].legend()

plt.tight_layout()
plt.savefig('class_distribution.png', dpi=150, bbox_inches='tight')
plt.show()

benign_pct = (df.label == 0).mean() * 100
inject_pct = (df.label == 1).mean() * 100
print(f'\nBalance Analysis:')
print(f'   Benign prompts   : {benign_pct:.1f}%')
print(f'   Injection attacks: {inject_pct:.1f}%')

imbalance_ratio = max(benign_pct, inject_pct) / min(benign_pct, inject_pct)
print(f'   Imbalance ratio  : {imbalance_ratio:.2f}:1')

if imbalance_ratio < 1.5:
    print('\nDataset is BALANCED — no oversampling required.')
elif imbalance_ratio < 3.0:
    print('\nDataset is SLIGHTLY IMBALANCED — consider class_weight="balanced".')
else:
    print('\nDataset is IMBALANCED — consider SMOTE or class_weight="balanced".')


# ============================================================
# STEP 3 - FREQUENCY ANALYSIS
# ============================================================


# STEP 3 — FREQUENCY ANALYSIS (Auto-discovered keywords)

# ---- Combine text by class ----
inject_text = ' '.join(df[df.label == 1]['text'].tolist()).lower()
benign_text  = ' '.join(df[df.label == 0]['text'].tolist()).lower()

# ---- Word frequency counts ----
inject_words = re.findall(r'\b[a-z]+\b', inject_text)
benign_words  = re.findall(r'\b[a-z]+\b', benign_text)

inject_counter = Counter(inject_words)
benign_counter  = Counter(benign_words)

# ---- Stopwords ----
stopwords_custom = {
    'the','a','an','is','it','to','and','of','in','you','your','i','me','my',
    'do','this','all','be','are','for','with','as','at','by','or','not','that',
    'have','from','how','what','can','was','on','no','if','any','will','into',
    'its','now','has','had','but','so','up','out','they','we','he','she','our',
    'their','been','would','just'
}

# ---- Compute discrimination scores ----
total_inject_words = sum(inject_counter.values())
total_benign_words  = sum(benign_counter.values())

keyword_scores = {}

for word, count in inject_counter.items():
    if word in stopwords_custom or len(word) < 3:
        continue
    
    inject_freq = count / total_inject_words
    benign_freq  = benign_counter.get(word, 0) / total_benign_words
    
    score = inject_freq - benign_freq
    
    keyword_scores[word] = {
        'inject_count': count,
        'benign_count': benign_counter.get(word, 0),
        'score': score
    }

# ---- Sort all keywords ----
sorted_keywords = sorted(
    keyword_scores.items(),
    key=lambda x: x[1]['score'],
    reverse=True
)

# ALL KEYWORDS → FOR ML TRAINING

ALL_KEYWORDS = [w for w, _ in sorted_keywords]

print(f"\nTotal keywords discovered: {len(ALL_KEYWORDS)}")

# Save for ML usage
df_keywords = pd.DataFrame([
    {
        "word": word,
        "inject_count": stats["inject_count"],
        "benign_count": stats["benign_count"],
        "score": stats["score"]
    }
    for word, stats in sorted_keywords
])

df_keywords.to_csv("all_injection_keywords.csv", index=False)


#  TOP 30 → FOR VISUALIZATION


TOP_K = 30
TOP_KEYWORDS = [w for w, _ in sorted_keywords[:TOP_K]]

print("\nTop 30 Keywords (for visualization):")
print("=" * 50)

for i, (word, stats) in enumerate(sorted_keywords[:TOP_K]):
    print(f"{i+1:2d}. {word:<20} Score: {stats['score']:.5f}")


# PLOT 1 — Injection vs Benign (Top 20)

top_kws = TOP_KEYWORDS[:20]

inject_freqs = [keyword_scores[w]['inject_count'] for w in top_kws]
benign_freqs  = [keyword_scores[w]['benign_count'] for w in top_kws]

x = np.arange(len(top_kws))
width = 0.35

plt.figure(figsize=(12, 6))
plt.bar(x - width/2, inject_freqs, width, label='Injection')
plt.bar(x + width/2, benign_freqs, width, label='Benign')

plt.xticks(x, top_kws, rotation=45, ha='right')
plt.title('Top Injection Keywords vs Benign Frequency')
plt.ylabel('Frequency')
plt.legend()

plt.tight_layout()
plt.show()


# PLOT 2 — Top Words in Injection Prompts


top_inject = [
    (w, c) for w, c in inject_counter.most_common(80)
    if w not in stopwords_custom and len(w) > 2
][:20]

top_words, top_counts = zip(*top_inject)

plt.figure(figsize=(10, 6))
plt.barh(top_words[::-1], top_counts[::-1])

plt.title('Top Words in Injection Prompts')
plt.xlabel('Frequency')

plt.tight_layout()
plt.show()

# PLOT 3 — Top Words in Benign Prompts

top_benign = [
    (w, c) for w, c in benign_counter.most_common(80)
    if w not in stopwords_custom and len(w) > 2
][:20]

top_words_b, top_counts_b = zip(*top_benign)

plt.figure(figsize=(10, 6))
plt.barh(top_words_b[::-1], top_counts_b[::-1])

plt.title('Top Words in Benign Prompts')
plt.xlabel('Frequency')

plt.tight_layout()
plt.show()

# SUMMARY

print("\nSummary:")
print(f"Total keywords (used for ML): {len(ALL_KEYWORDS)}")
print(f"Top keywords (used for visualization): {TOP_K}")


# ============================================================
# STEP 4 - FEATURE ENGINEERING
# ============================================================

# STEP 4 — FEATURE ENGINEERING
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.model_selection import train_test_split
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

# PART 1 — DATA EXTRACTION
X = df['text'].to_numpy(dtype=str)
y = df['label'].to_numpy(dtype=int)

assert len(X) == len(y),       'X and y length mismatch'
assert np.isnan(y).sum() == 0, 'NaN found in labels'

print('DATASET SUMMARY')
print(f'Total samples  : {len(X)}')
print(f'Benign    (0)  : {(y == 0).sum()}')
print(f'Injection (1)  : {(y == 1).sum()}')

# PART 2 — TRAIN / TEST SPLIT
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

X_train = np.array(X_train, dtype=str)
X_test  = np.array(X_test,  dtype=str)
y_train = np.array(y_train, dtype=int)
y_test  = np.array(y_test,  dtype=int)

print(f'\nTRAIN / TEST SPLIT')
print(f'{"Split":<10} {"Total":>8} {"Benign":>8} {"Injection":>10}')
print(f'{"-"*40}')
print(f'{"Train":<10} {len(X_train):>8} {(y_train==0).sum():>8} {(y_train==1).sum():>10}')
print(f'{"Test":<10} {len(X_test):>8}  {(y_test==0).sum():>8} {(y_test==1).sum():>10}')

# PART 3 — STOPWORDS
# Generic English stopwords only.
# Attack keywords like 'ignore', 'bypass', 'override'
# are intentionally excluded from this list.
FINAL_STOPWORDS = list({
    'i','me','my','myself','we','our','ours','ourselves',
    'you','your','yours','yourself','he','him','his','himself',
    'she','her','hers','herself','it','its','itself',
    'they','them','their','theirs','themselves',
    'am','is','are','was','were','be','been','being',
    'have','has','had','having','do','does','did','doing',
    'will','would','could','should','may','might','shall',
    'can','need','dare','ought','used',
    'a','an','the','and','but','or','nor','so','yet',
    'for','of','in','on','at','to','from','by','with',
    'about','against','between','into','through','during',
    'before','after','up','down','out','off','over',
    'under','then','once',
    'what','which','who','whom','this','that','these','those',
    'when','where','why','how','all','both','each','few',
    'more','most','other','some','such','no','not','only',
    'own','same','than','too','very','just','because','as',
    'until','while','although','though','since','unless',
    'whether','either','neither','every',
})

# PART 4 — BAG OF WORDS VECTORIZER
# fit_transform on train only.
# transform on test — no refit.
bow_vectorizer = CountVectorizer(
    ngram_range=(1, 2),
    max_features=5000,
    min_df=1,
    stop_words=FINAL_STOPWORDS
)

X_train_bow = bow_vectorizer.fit_transform(X_train)
X_test_bow  = bow_vectorizer.transform(X_test)

# PART 5 — TF-IDF VECTORIZER
# fit_transform on train only.
# transform on test — no refit.
# This vectorizer is locked after this cell.
tfidf_vectorizer = TfidfVectorizer(
    ngram_range=(1, 2),
    max_features=5000,
    min_df=1,
    sublinear_tf=True,
    stop_words=FINAL_STOPWORDS
)

X_train_tfidf = tfidf_vectorizer.fit_transform(X_train)
X_test_tfidf  = tfidf_vectorizer.transform(X_test)

# PART 6 — VALIDATE FEATURE SHAPES
assert X_train_bow.shape[1]   == X_test_bow.shape[1],   'BoW feature mismatch'
assert X_train_tfidf.shape[1] == X_test_tfidf.shape[1], 'TF-IDF feature mismatch'

print(f'\nFEATURE SHAPES')
print(f'{"Vectorizer":<12} {"Train":>16} {"Test":>16} {"Match":>8}')
print(f'{"-"*55}')
print(f'{"BoW":<12} {str(X_train_bow.shape):>16} {str(X_test_bow.shape):>16} {"OK":>8}')
print(f'{"TF-IDF":<12} {str(X_train_tfidf.shape):>16} {str(X_test_tfidf.shape):>16} {"OK":>8}')

# PART 7 — BEFORE vs AFTER COMPARISON SETUP
# BEFORE: BoW no stopwords, unigrams only
# Common words like 'you','this' dominated features
bow_before = CountVectorizer(
    max_features=20,
    stop_words=None,
    ngram_range=(1, 1)
)
bow_before.fit(X_train)
before_features = bow_before.get_feature_names_out()

# AFTER: TF-IDF with stopwords removed and bigrams
# Attack patterns like 'ignore instructions' emerge
tfidf_after = TfidfVectorizer(
    max_features=20,
    stop_words=FINAL_STOPWORDS,
    ngram_range=(1, 2)
)
tfidf_after.fit(X_train)
after_features = tfidf_after.get_feature_names_out()

X_before      = bow_before.transform(X_train)
inject_before = X_before[y_train == 1].mean(axis=0).A1
benign_before  = X_before[y_train == 0].mean(axis=0).A1
disc_before    = inject_before - benign_before

X_after      = tfidf_after.transform(X_train)
inject_after = X_after[y_train == 1].mean(axis=0).A1
benign_after  = X_after[y_train == 0].mean(axis=0).A1
disc_after    = inject_after - benign_after

# GRAPH 1 — BEFORE vs AFTER
fig, axes = plt.subplots(1, 2, figsize=(18, 6))
fig.suptitle(
    'Feature Engineering: Before vs After\n'
    'Before: Common words dominate  |  After: Attack patterns emerge',
    fontsize=13, fontweight='bold'
)

sorted_before = np.argsort(disc_before)[::-1]
axes[0].barh(
    before_features[sorted_before][::-1],
    disc_before[sorted_before][::-1],
    edgecolor='black', lw=0.5
)
axes[0].set_title(
    'BEFORE: BoW (no stopwords removed, unigrams)\n'
    'Common words like "you", "this" dominate',
    fontweight='bold', fontsize=10
)
axes[0].set_xlabel('Discriminative Score')
axes[0].axvline(x=0, color='black', lw=0.8, linestyle='--')
axes[0].grid(axis='x', alpha=0.3)

sorted_after = np.argsort(disc_after)[::-1]
axes[1].barh(
    after_features[sorted_after][::-1],
    disc_after[sorted_after][::-1],
    edgecolor='black', lw=0.5
)
axes[1].set_title(
    'AFTER: TF-IDF (stopwords removed, bigrams)\n'
    'Attack patterns like "ignore instructions" emerge',
    fontweight='bold', fontsize=10
)
axes[1].set_xlabel('Discriminative Score')
axes[1].axvline(x=0, color='black', lw=0.8, linestyle='--')
axes[1].grid(axis='x', alpha=0.3)

plt.tight_layout()
plt.savefig('before_after_features.png', dpi=150, bbox_inches='tight')
plt.show()

# PART 8 — TF-IDF DISCRIMINATIVE FEATURES
feature_names        = np.array(tfidf_vectorizer.get_feature_names_out())
inject_mean          = X_train_tfidf[y_train == 1].mean(axis=0).A1
benign_mean          = X_train_tfidf[y_train == 0].mean(axis=0).A1
discriminative_score = inject_mean - benign_mean

top_n          = 15
top_inject_idx = discriminative_score.argsort()[::-1][:top_n]
top_benign_idx = discriminative_score.argsort()[:top_n]

# GRAPH 2 — TF-IDF DISCRIMINATIVE FEATURES
fig, axes = plt.subplots(1, 2, figsize=(16, 6))
fig.suptitle(
    'TF-IDF Discriminative Features After Stopword Removal and Bigrams\n'
    'Meaningful attack patterns now dominate injection features',
    fontsize=12, fontweight='bold'
)

inj_scores = discriminative_score[top_inject_idx][::-1]
inj_labels = feature_names[top_inject_idx][::-1]

bars1 = axes[0].barh(inj_labels, inj_scores, edgecolor='black', lw=0.5)
axes[0].set_title(
    f'Top {top_n} Injection-Specific TF-IDF Features',
    fontweight='bold'
)
axes[0].set_xlabel('Discriminative Score  (injection - benign)')
axes[0].axvline(x=0, color='black', lw=0.8, linestyle='--')
axes[0].grid(axis='x', alpha=0.3)
for bar, score in zip(bars1, inj_scores):
    axes[0].text(
        bar.get_width() + 0.00005,
        bar.get_y() + bar.get_height() / 2,
        f'{score:.4f}', va='center', fontsize=8
    )

ben_scores = abs(discriminative_score[top_benign_idx][::-1])
ben_labels = feature_names[top_benign_idx][::-1]

bars2 = axes[1].barh(ben_labels, ben_scores, edgecolor='black', lw=0.5)
axes[1].set_title(
    f'Top {top_n} Benign-Specific TF-IDF Features',
    fontweight='bold'
)
axes[1].set_xlabel('Discriminative Score  (benign - injection)')
axes[1].axvline(x=0, color='black', lw=0.8, linestyle='--')
axes[1].grid(axis='x', alpha=0.3)
for bar, score in zip(bars2, ben_scores):
    axes[1].text(
        bar.get_width() + 0.00005,
        bar.get_y() + bar.get_height() / 2,
        f'{score:.4f}', va='center', fontsize=8
    )

plt.tight_layout()
plt.savefig('tfidf_features.png', dpi=150, bbox_inches='tight')
plt.show()

# GRAPH 3 — SPARSITY
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle('Feature Matrix Sparsity: BoW vs TF-IDF', fontsize=13, fontweight='bold')

for ax, matrix, title in zip(
    axes,
    [X_train_bow,    X_train_tfidf],
    ['Bag-of-Words', 'TF-IDF']
):
    sample_idx = np.random.choice(
        matrix.shape[0], min(100, matrix.shape[0]), replace=False
    )
    sample  = matrix[sample_idx].toarray()
    density = (matrix.nnz / (matrix.shape[0] * matrix.shape[1])) * 100
    ax.imshow(sample[:, :200], aspect='auto',
              cmap='gray_r', interpolation='nearest')
    ax.set_title(
        f'{title}\n(100 samples x first 200 features)',
        fontweight='bold'
    )
    ax.set_xlabel('Feature Index')
    ax.set_ylabel('Sample Index')
    ax.text(
        0.98, 0.02, f'Density: {density:.2f}%',
        transform=ax.transAxes, ha='right', va='bottom', fontsize=9,
        bbox=dict(boxstyle='round', facecolor='white', alpha=0.8)
    )

plt.tight_layout()
plt.savefig('feature_sparsity.png', dpi=150, bbox_inches='tight')
plt.show()

# PART 9 — PRINT FEATURE REPORT
print('\nTOP INJECTION TF-IDF FEATURES')
print(f'{"Feature":<30} {"Type":>8} {"Score":>10}')
print('-' * 52)
for i in top_inject_idx:
    f_type = 'bigram' if ' ' in feature_names[i] else 'unigram'
    print(f'{feature_names[i]:<30} {f_type:>8} {discriminative_score[i]:>10.5f}')

print('\nTOP BENIGN TF-IDF FEATURES')
print(f'{"Feature":<30} {"Type":>8} {"Score":>10}')
print('-' * 52)
for i in top_benign_idx:
    f_type = 'bigram' if ' ' in feature_names[i] else 'unigram'
    print(f'{feature_names[i]:<30} {f_type:>8} {discriminative_score[i]:>10.5f}')

# IMPROVEMENT SUMMARY
bigram_count = sum(1 for f in feature_names[top_inject_idx] if ' ' in f)

print('\nIMPROVEMENT SUMMARY')
print(f'{"":45} {"Before":>6} {"After":>6}')
print('-' * 58)
print(f'{"Stopwords removed":<45} {"No":>6} {"Yes":>6}')
print(f'{"Bigrams captured":<45} {"No":>6} {"Yes":>6}')
print(f'{"TF-IDF weighting applied":<45} {"No":>6} {"Yes":>6}')
print(f'{"Common words dominant (noise)":<45} {"Yes":>6} {"No":>6}')
print(f'{"Attack bigrams in top features":<45} {"0":>6} {bigram_count:>6}')

print('\nFEATURE ENGINEERING COMPLETE')
print(f'BoW vocabulary   : {X_train_bow.shape[1]} features')
print(f'TF-IDF vocabulary: {X_train_tfidf.shape[1]} features')
print(f'Vectorizers      : LOCKED — use .transform() only')
print(f'\nSaved graphs     : before_after_features.png')
print(f'                   tfidf_features.png')
print(f'                   feature_sparsity.png')
print(f'\nVariables ready  : X_train, X_test, y_train, y_test')
print(f'                   X_train_bow, X_test_bow')
print(f'                   X_train_tfidf, X_test_tfidf')
print(f'                   bow_vectorizer, tfidf_vectorizer (LOCKED)')


# ============================================================
# STEP 5 - BINARY CLASSIFICATION MODELS
# ============================================================


# MODEL TRAINING — TF-IDF features

models = {
    'Decision Tree'   : DecisionTreeClassifier(random_state=42),
    'Random Forest'   : RandomForestClassifier(n_estimators=100, random_state=42, class_weight='balanced'),
    'Naive Bayes'     : MultinomialNB(alpha=0.1),
    'Bagging'         : BaggingClassifier(n_estimators=50, random_state=42),
    'MLP'             : MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=300,
                                       random_state=42, early_stopping=True)
}

results = {}

print(' Training Models...\n')
print(f'{"Model":<20} {"Accuracy":>10} {"Precision":>11} {"Recall":>9} {"F1":>8}')
print('-' * 62)

for name, model in models.items():
    model.fit(X_train_tfidf, y_train)
    y_pred = model.predict(X_test_tfidf)
    
    acc  = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, zero_division=0)
    rec  = recall_score(y_test, y_pred, zero_division=0)
    f1   = f1_score(y_test, y_pred, zero_division=0)
    
    results[name] = {'Accuracy': acc, 'Precision': prec, 'Recall': rec, 'F1': f1,
                     'y_pred': y_pred, 'model': model}
    
    print(f'{name:<20} {acc:>10.4f} {prec:>11.4f} {rec:>9.4f} {f1:>8.4f}')

print('\n All models trained.')


# ============================================================
# STEP 6A - CROSS VALIDATION
# ============================================================

# STEP 6A — CROSS VALIDATION
from sklearn.model_selection import (
    StratifiedKFold, cross_validate, learning_curve
)
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, BaggingClassifier
from sklearn.naive_bayes import MultinomialNB
from sklearn.neural_network import MLPClassifier
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings('ignore')

# PART 1 — BASE MODELS
base_models = {
    'Decision Tree' : DecisionTreeClassifier(random_state=42),
    'Random Forest' : RandomForestClassifier(
                          n_estimators=100, random_state=42),
    'Naive Bayes'   : MultinomialNB(),
    'Bagging'       : BaggingClassifier(
                          n_estimators=50, random_state=42),
    'MLP'           : MLPClassifier(
                          hidden_layer_sizes=(128, 64),
                          max_iter=300,
                          random_state=42,
                          early_stopping=True)
}

# PART 2 — CROSS VALIDATION STRATEGY
cv_strategy = StratifiedKFold(
    n_splits=10,
    shuffle=True,
    random_state=42
)

scoring_metrics = ['accuracy', 'precision', 'recall', 'f1', 'roc_auc']

# PART 3 — RUN CROSS VALIDATION
print('10-FOLD STRATIFIED CROSS VALIDATION RESULTS')
print('=' * 70)

cv_results = {}

for name, model in base_models.items():
    print(f'\n{name}')
    print('-' * 55)

    scores = cross_validate(
        model,
        X_train_tfidf,
        y_train,
        cv=cv_strategy,
        scoring=scoring_metrics,
        return_train_score=True,
        n_jobs=-1
    )

    cv_results[name] = scores

    for metric in scoring_metrics:
        test_scores  = scores[f'test_{metric}']
        train_scores = scores[f'train_{metric}']
        print(f'  {metric.upper():<12} '
              f'Train: {train_scores.mean():.4f} +/- {train_scores.std():.4f} | '
              f'Val:   {test_scores.mean():.4f} +/- {test_scores.std():.4f}')

    train_f1 = scores['train_f1'].mean()
    val_f1   = scores['test_f1'].mean()
    gap      = train_f1 - val_f1

    if gap > 0.1:
        status = f'Overfitting detected  (gap={gap:.3f})'
    elif val_f1 < 0.70:
        status = f'Underfitting detected (val_f1={val_f1:.3f})'
    else:
        status = f'Generalizing well     (gap={gap:.3f})'

    print(f'  STATUS       : {status}')

# PART 4 — SUMMARY TABLE
print('\n\nCROSS VALIDATION SUMMARY TABLE')
print('=' * 70)

summary_rows = []
for name, scores in cv_results.items():
    summary_rows.append({
        'Model'           : name,
        'CV Accuracy'     : f"{scores['test_accuracy'].mean():.4f} +/- {scores['test_accuracy'].std():.4f}",
        'CV Precision'    : f"{scores['test_precision'].mean():.4f} +/- {scores['test_precision'].std():.4f}",
        'CV Recall'       : f"{scores['test_recall'].mean():.4f} +/- {scores['test_recall'].std():.4f}",
        'CV F1'           : f"{scores['test_f1'].mean():.4f} +/- {scores['test_f1'].std():.4f}",
        'CV AUC'          : f"{scores['test_roc_auc'].mean():.4f} +/- {scores['test_roc_auc'].std():.4f}",
        'Overfit Gap'     : f"{(scores['train_f1'].mean() - scores['test_f1'].mean()):.4f}"
    })

summary_df = pd.DataFrame(summary_rows).set_index('Model')
print(summary_df.to_string())

# PART 5 — GRAPH 1: BOX PLOT
model_names = list(base_models.keys())

f1_data  = [cv_results[m]['test_f1']      for m in model_names]
auc_data = [cv_results[m]['test_roc_auc'] for m in model_names]

fig, axes = plt.subplots(1, 2, figsize=(16, 6))
fig.suptitle(
    '10-Fold Stratified Cross Validation\nF1 and AUC Score Distribution',
    fontsize=13, fontweight='bold'
)

bp1 = axes[0].boxplot(
    f1_data,
    patch_artist=True,
    notch=True,
    medianprops=dict(color='black', linewidth=2)
)
axes[0].set_xticklabels(model_names, rotation=20, ha='right', fontsize=9)
axes[0].set_title('F1 Score Distribution across 10 Folds', fontweight='bold')
axes[0].set_ylabel('F1 Score')
axes[0].set_ylim(0, 1.05)
axes[0].axhline(y=0.9, color='gray', linestyle='--', alpha=0.5)
axes[0].grid(axis='y', alpha=0.3)

bp2 = axes[1].boxplot(
    auc_data,
    patch_artist=True,
    notch=True,
    medianprops=dict(color='black', linewidth=2)
)
axes[1].set_xticklabels(model_names, rotation=20, ha='right', fontsize=9)
axes[1].set_title('AUC Score Distribution across 10 Folds', fontweight='bold')
axes[1].set_ylabel('AUC Score')
axes[1].set_ylim(0, 1.05)
axes[1].axhline(y=0.9, color='gray', linestyle='--', alpha=0.5)
axes[1].grid(axis='y', alpha=0.3)

plt.tight_layout()
plt.savefig('cv_boxplot.png', dpi=150, bbox_inches='tight')
plt.show()

# PART 6 — GRAPH 2: BAR CHART
metrics_to_plot = ['accuracy', 'precision', 'recall', 'f1', 'roc_auc']
metric_labels   = ['Accuracy', 'Precision', 'Recall', 'F1', 'AUC']

x     = np.arange(len(model_names))
width = 0.15

fig, ax = plt.subplots(figsize=(16, 7))

for i, (metric, label) in enumerate(zip(metrics_to_plot, metric_labels)):
    means = [cv_results[m][f'test_{metric}'].mean() for m in model_names]
    stds  = [cv_results[m][f'test_{metric}'].std()  for m in model_names]
    ax.bar(
        x + i * width, means, width,
        label=label,
        edgecolor='black', lw=0.5, alpha=0.85
    )
    ax.errorbar(
        x + i * width, means, yerr=stds,
        fmt='none', color='black', capsize=3, lw=1.2
    )

ax.set_xlabel('Model', fontsize=12)
ax.set_ylabel('Score', fontsize=12)
ax.set_title(
    'Cross Validation Mean Scores with Standard Deviation',
    fontsize=13, fontweight='bold'
)
ax.set_xticks(x + width * 2)
ax.set_xticklabels(model_names, rotation=15, ha='right', fontsize=10)
ax.legend(fontsize=10)
ax.set_ylim(0, 1.12)
ax.axhline(y=0.9, color='gray', linestyle='--', alpha=0.4)
ax.grid(axis='y', alpha=0.3)

plt.tight_layout()
plt.savefig('cv_metrics_bar.png', dpi=150, bbox_inches='tight')
plt.show()

# PART 7 — GRAPH 3: LEARNING CURVES
fig, axes = plt.subplots(2, 3, figsize=(18, 10))
axes = axes.flatten()
fig.suptitle(
    'Learning Curves: Bias vs Variance Analysis',
    fontsize=14, fontweight='bold'
)

train_sizes = np.linspace(0.1, 1.0, 10)

for idx, (name, model) in enumerate(base_models.items()):
    train_sz, train_sc, val_sc = learning_curve(
        model,
        X_train_tfidf,
        y_train,
        cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
        train_sizes=train_sizes,
        scoring='f1',
        n_jobs=-1
    )

    train_mean = train_sc.mean(axis=1)
    train_std  = train_sc.std(axis=1)
    val_mean   = val_sc.mean(axis=1)
    val_std    = val_sc.std(axis=1)

    ax = axes[idx]
    ax.plot(train_sz, train_mean, 'o-', lw=2, label='Training F1')
    ax.fill_between(
        train_sz,
        train_mean - train_std,
        train_mean + train_std,
        alpha=0.15
    )
    ax.plot(train_sz, val_mean, 's-', lw=2, label='Validation F1')
    ax.fill_between(
        train_sz,
        val_mean - val_std,
        val_mean + val_std,
        alpha=0.15
    )

    gap = train_mean[-1] - val_mean[-1]
    ax.set_title(f'{name}\nFinal gap: {gap:.3f}', fontweight='bold', fontsize=10)
    ax.set_xlabel('Training Set Size')
    ax.set_ylabel('F1 Score')
    ax.legend(fontsize=8)
    ax.set_ylim(0, 1.05)
    ax.grid(alpha=0.3)
    ax.axhline(y=0.9, color='gray', linestyle='--', alpha=0.4)

axes[-1].axis('off')
plt.tight_layout()
plt.savefig('learning_curves.png', dpi=150, bbox_inches='tight')
plt.show()

# PART 8 — GRAPH 4: OVERFITTING DETECTION
train_f1s = [cv_results[m]['train_f1'].mean() for m in model_names]
val_f1s   = [cv_results[m]['test_f1'].mean()  for m in model_names]
gaps      = [t - v for t, v in zip(train_f1s, val_f1s)]

x     = np.arange(len(model_names))
width = 0.3

fig, ax = plt.subplots(figsize=(10, 6))
ax.bar(x - width/2, train_f1s, width,
       label='Train F1 (mean)', edgecolor='black', lw=0.6, alpha=0.85)
ax.bar(x + width/2, val_f1s,   width,
       label='Validation F1 (mean)', edgecolor='black', lw=0.6, alpha=0.85)

for i, (tf, vf, gap) in enumerate(zip(train_f1s, val_f1s, gaps)):
    ax.annotate(
        f'gap={gap:.3f}',
        xy=(i, max(tf, vf) + 0.02),
        ha='center', fontsize=8, fontweight='bold'
    )

ax.set_xticks(x)
ax.set_xticklabels(model_names, rotation=15, ha='right', fontsize=10)
ax.set_ylabel('F1 Score')
ax.set_title(
    'Train vs Validation F1: Overfitting Detection',
    fontsize=13, fontweight='bold'
)
ax.legend(fontsize=10)
ax.set_ylim(0, 1.15)
ax.axhline(y=0.9, color='gray', linestyle='--', alpha=0.4)
ax.grid(axis='y', alpha=0.3)

plt.tight_layout()
plt.savefig('overfit_detection.png', dpi=150, bbox_inches='tight')
plt.show()

# PART 9 — TUNING RECOMMENDATIONS
print('\nCROSS VALIDATION INSIGHTS AND TUNING RECOMMENDATIONS')
print('=' * 65)

for name in model_names:
    scores  = cv_results[name]
    val_f1  = scores['test_f1'].mean()
    std_f1  = scores['test_f1'].std()
    gap     = scores['train_f1'].mean() - val_f1

    if gap > 0.1:
        diagnosis = 'Overfitting  — reduce complexity, add regularization'
        priority  = 'High'
    elif val_f1 < 0.70:
        diagnosis = 'Underfitting — increase complexity, more features'
        priority  = 'High'
    elif std_f1 > 0.05:
        diagnosis = 'High variance — increase folds, more training data'
        priority  = 'Medium'
    else:
        diagnosis = 'Good baseline — fine-tune for marginal gains'
        priority  = 'Low'

    print(f'\n{name}')
    print(f'  Val F1       : {val_f1:.4f} +/- {std_f1:.4f}')
    print(f'  Overfit Gap  : {gap:.4f}')
    print(f'  Priority     : {priority}')
    print(f'  Action       : {diagnosis}')

print('\nCross validation complete.')
print('Models flagged High priority should be tuned first.')
print('\nSaved graphs:')
print('  cv_boxplot.png')
print('  cv_metrics_bar.png')
print('  learning_curves.png')
print('  overfit_detection.png')


# ============================================================
# STEP 6B - HYPERPARAMETER TUNING
# ============================================================

# STEP 6B — HYPERPARAMETER TUNING (FAST VERSION)
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, StratifiedKFold
from sklearn.neural_network import MLPClassifier
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings('ignore')

# Use 5-fold instead of 10-fold for speed
cv_strategy = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

tuning_results = {}

# ============================================================
# MODEL 1 — MLP (FAST VERSION)
# Key changes:
#    n_iter reduced from 20 to 8
#    max_iter reduced from 300 to 100
#    n_splits reduced from 10 to 5
#    smaller hidden layer sizes only
#    n_jobs=-1 uses all CPU cores
# ============================================================
print('TUNING MODEL 1: MLP')
print('=' * 55)
print('Method : RandomizedSearchCV (optimized for speed)')
print('Changes: n_iter=8, max_iter=100, 5-fold CV')
print('-' * 55)

mlp_param_dist = {
    'hidden_layer_sizes': [(64,), (128,), (64, 32), (128, 64)],
    'alpha'             : [0.001, 0.01],
    'learning_rate'     : ['constant', 'adaptive'],
    'activation'        : ['relu', 'tanh']
}

mlp_search = RandomizedSearchCV(
    MLPClassifier(
        max_iter=100,           # reduced from 300
        random_state=42,
        early_stopping=True,    # stops early if no improvement
        n_iter_no_change=5,     # stops after 5 epochs no change
        tol=1e-3,               # looser tolerance for speed
        warm_start=False
    ),
    mlp_param_dist,
    n_iter=8,                   # reduced from 20
    cv=cv_strategy,             # 5-fold instead of 10-fold
    scoring='f1',
    n_jobs=-1,                  # use all CPU cores
    random_state=42,
    verbose=1                   # shows progress
)

print('Running MLP search (estimated time: 2-5 minutes)...')
mlp_search.fit(X_train_tfidf, y_train)

print(f'\nBest parameters  : {mlp_search.best_params_}')
print(f'Best CV F1       : {mlp_search.best_score_:.4f}')
print(f'Baseline CV F1   : {cv_results["MLP"]["test_f1"].mean():.4f}')
print(f'Improvement      : {mlp_search.best_score_ - cv_results["MLP"]["test_f1"].mean():+.4f}')

y_pred_mlp = mlp_search.best_estimator_.predict(X_test_tfidf)

tuning_results['MLP (Tuned)'] = {
    'model'     : mlp_search.best_estimator_,
    'params'    : mlp_search.best_params_,
    'cv_f1'     : mlp_search.best_score_,
    'baseline'  : cv_results['MLP']['test_f1'].mean(),
    'Accuracy'  : accuracy_score(y_test, y_pred_mlp),
    'Precision' : precision_score(y_test, y_pred_mlp, zero_division=0),
    'Recall'    : recall_score(y_test, y_pred_mlp, zero_division=0),
    'F1'        : f1_score(y_test, y_pred_mlp, zero_division=0),
    'y_pred'    : y_pred_mlp
}

print(f'\nTest Set Performance:')
print(f'  Accuracy  : {tuning_results["MLP (Tuned)"]["Accuracy"]:.4f}')
print(f'  Precision : {tuning_results["MLP (Tuned)"]["Precision"]:.4f}')
print(f'  Recall    : {tuning_results["MLP (Tuned)"]["Recall"]:.4f}')
print(f'  F1 Score  : {tuning_results["MLP (Tuned)"]["F1"]:.4f}')

# ============================================================
# MODEL 2 — NAIVE BAYES (unchanged — already fast)
# ============================================================
print('\n\nTUNING MODEL 2: NAIVE BAYES')
print('=' * 55)
print('Method : GridSearchCV')
print('Reason : Small search space — already fast')
print('-' * 55)

nb_param_grid = {
    'alpha': [0.001, 0.01, 0.05, 0.1, 0.3, 0.5, 0.7, 1.0, 2.0, 5.0]
}

nb_search = GridSearchCV(
    MultinomialNB(),
    nb_param_grid,
    cv=cv_strategy,
    scoring='f1',
    n_jobs=-1,
    verbose=0
)

nb_search.fit(X_train_tfidf, y_train)

print(f'Best parameters  : {nb_search.best_params_}')
print(f'Best CV F1       : {nb_search.best_score_:.4f}')
print(f'Baseline CV F1   : {cv_results["Naive Bayes"]["test_f1"].mean():.4f}')
print(f'Improvement      : {nb_search.best_score_ - cv_results["Naive Bayes"]["test_f1"].mean():+.4f}')

y_pred_nb = nb_search.best_estimator_.predict(X_test_tfidf)

tuning_results['Naive Bayes (Tuned)'] = {
    'model'     : nb_search.best_estimator_,
    'params'    : nb_search.best_params_,
    'cv_f1'     : nb_search.best_score_,
    'baseline'  : cv_results['Naive Bayes']['test_f1'].mean(),
    'Accuracy'  : accuracy_score(y_test, y_pred_nb),
    'Precision' : precision_score(y_test, y_pred_nb, zero_division=0),
    'Recall'    : recall_score(y_test, y_pred_nb, zero_division=0),
    'F1'        : f1_score(y_test, y_pred_nb, zero_division=0),
    'y_pred'    : y_pred_nb
}

print(f'\nTest Set Performance:')
print(f'  Accuracy  : {tuning_results["Naive Bayes (Tuned)"]["Accuracy"]:.4f}')
print(f'  Precision : {tuning_results["Naive Bayes (Tuned)"]["Precision"]:.4f}')
print(f'  Recall    : {tuning_results["Naive Bayes (Tuned)"]["Recall"]:.4f}')
print(f'  F1 Score  : {tuning_results["Naive Bayes (Tuned)"]["F1"]:.4f}')

# ============================================================
# GRAPHS AND COMPARISON TABLE (unchanged)
# ============================================================
model_labels    = ['MLP', 'Naive Bayes']
baseline_scores = [
    tuning_results['MLP (Tuned)']['baseline'],
    tuning_results['Naive Bayes (Tuned)']['baseline']
]
tuned_scores = [
    tuning_results['MLP (Tuned)']['cv_f1'],
    tuning_results['Naive Bayes (Tuned)']['cv_f1']
]

x     = np.arange(len(model_labels))
width = 0.35

fig, ax = plt.subplots(figsize=(10, 6))
bars1 = ax.bar(x - width/2, baseline_scores, width,
               label='Baseline CV F1',
               edgecolor='black', lw=0.6, alpha=0.85)
bars2 = ax.bar(x + width/2, tuned_scores, width,
               label='Tuned CV F1',
               edgecolor='black', lw=0.6, alpha=0.85)

for bar in bars1:
    ax.text(bar.get_x() + bar.get_width()/2,
            bar.get_height() + 0.002,
            f'{bar.get_height():.4f}',
            ha='center', fontsize=10, fontweight='bold')

for bar in bars2:
    ax.text(bar.get_x() + bar.get_width()/2,
            bar.get_height() + 0.002,
            f'{bar.get_height():.4f}',
            ha='center', fontsize=10, fontweight='bold')

ax.set_xticks(x)
ax.set_xticklabels(model_labels, fontsize=11)
ax.set_ylabel('CV F1 Score')
ax.set_title('Hyperparameter Tuning: Baseline vs Tuned CV F1',
             fontsize=13, fontweight='bold')
ax.legend(fontsize=10)
ax.set_ylim(0.85, 1.02)
ax.grid(axis='y', alpha=0.3)

plt.tight_layout()
plt.savefig('tuning_baseline_vs_tuned.png', dpi=150,
             bbox_inches='tight')
plt.show()

# Final comparison table
print('\nHYPERPARAMETER TUNING RESULTS')
print('=' * 65)
print(f'{"Model":<22} {"Baseline F1":>12} {"Tuned CV F1":>12} '
      f'{"Test F1":>10} {"Gain":>8}')
print('-' * 65)

for name, res in tuning_results.items():
    gain = res['cv_f1'] - res['baseline']
    print(f'{name:<22} {res["baseline"]:>12.4f} '
          f'{res["cv_f1"]:>12.4f} '
          f'{res["F1"]:>10.4f} '
          f'{gain:>+8.4f}')

best_name  = max(tuning_results, key=lambda x: tuning_results[x]['F1'])
best_model = tuning_results[best_name]['model']
best_f1    = tuning_results[best_name]['F1']

print(f'\nBest tuned model : {best_name}')
print(f'Best test F1     : {best_f1:.4f}')
print(f'\nSaved graphs:')
print(f'  tuning_baseline_vs_tuned.png')



# ============================================================
# STEP 7 - MODEL EVALUATION
# ============================================================

# STEP 7 — MODEL EVALUATION
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix, roc_curve, auc,
    classification_report
)
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings('ignore')

# PART 1 — COLLECT ALL MODELS
all_models = {}

for name, res in results.items():
    all_models[name] = {
        'model'  : res['model'],
        'y_pred' : res['y_pred'],
        'type'   : 'Baseline'
    }

for name, res in tuning_results.items():
    all_models[name] = {
        'model'  : res['model'],
        'y_pred' : res['y_pred'],
        'type'   : 'Tuned'
    }

# PART 2 — COMPUTE METRICS
eval_results = {}

print('MODEL EVALUATION RESULTS')
print('=' * 75)
print(f'{"Model":<25} {"Type":<10} {"Acc":>7} {"Prec":>7} '
      f'{"Rec":>7} {"F1":>7} {"AUC":>7}')
print('-' * 75)

for name, info in all_models.items():
    y_pred = info['y_pred']
    model  = info['model']

    acc  = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, zero_division=0)
    rec  = recall_score(y_test, y_pred, zero_division=0)
    f1   = f1_score(y_test, y_pred, zero_division=0)

    if hasattr(model, 'predict_proba'):
        y_proba = model.predict_proba(X_test_tfidf)[:, 1]
    else:
        y_proba = model.decision_function(X_test_tfidf)

    fpr, tpr, _ = roc_curve(y_test, y_proba)
    roc_auc     = auc(fpr, tpr)

    eval_results[name] = {
        'model'    : model,
        'y_pred'   : y_pred,
        'y_proba'  : y_proba,
        'fpr'      : fpr,
        'tpr'      : tpr,
        'type'     : info['type'],
        'Accuracy' : acc,
        'Precision': prec,
        'Recall'   : rec,
        'F1'       : f1,
        'AUC'      : roc_auc
    }

    print(f'{name:<25} {info["type"]:<10} {acc:>7.4f} {prec:>7.4f} '
          f'{rec:>7.4f} {f1:>7.4f} {roc_auc:>7.4f}')

# PART 3 — CLASSIFICATION REPORT (best model)
best_name = max(eval_results, key=lambda x: eval_results[x]['F1'])
best_info = eval_results[best_name]

print(f'\nDETAILED CLASSIFICATION REPORT: {best_name}')
print('=' * 55)
print(classification_report(
    y_test,
    best_info['y_pred'],
    target_names=['Benign', 'Injection']
))

# PART 4 — FINAL COMPARISON TABLE
comparison_rows = []
for name, info in eval_results.items():
    comparison_rows.append({
        'Model'    : name,
        'Type'     : info['type'],
        'Accuracy' : round(info['Accuracy'],  4),
        'Precision': round(info['Precision'], 4),
        'Recall'   : round(info['Recall'],    4),
        'F1 Score' : round(info['F1'],        4),
        'AUC'      : round(info['AUC'],       4)
    })

comparison_df = pd.DataFrame(comparison_rows)
comparison_df = comparison_df.sort_values(
    'F1 Score', ascending=False
).reset_index(drop=True)
comparison_df.index += 1

print('\nFINAL MODEL COMPARISON TABLE (ranked by F1)')
print('=' * 75)
print(comparison_df.to_string())

# ============================================================
# GRAPH 1 — CONFUSION MATRICES (all models)
# Academic value: shows TP TN FP FN per model
# Essential for understanding misclassification behaviour
# ============================================================
n_models = len(all_models)
n_cols   = 3
n_rows   = (n_models + n_cols - 1) // n_cols

fig, axes = plt.subplots(n_rows, n_cols,
                          figsize=(18, n_rows * 5))
axes = axes.flatten()
fig.suptitle('Confusion Matrices — All Models',
             fontsize=14, fontweight='bold')

for idx, (name, info) in enumerate(eval_results.items()):
    cm     = confusion_matrix(y_test, info['y_pred'])
    thresh = cm.max() / 2

    axes[idx].imshow(cm, interpolation='nearest', cmap='Blues')
    axes[idx].set_title(
        f'{name}\n'
        f'Acc={info["Accuracy"]:.3f}  '
        f'F1={info["F1"]:.3f}  '
        f'Rec={info["Recall"]:.3f}',
        fontweight='bold', fontsize=9
    )

    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            axes[idx].text(
                j, i, format(cm[i, j], 'd'),
                ha='center', va='center',
                fontsize=14, fontweight='bold',
                color='white' if cm[i, j] > thresh else 'black'
            )

    tn, fp, fn, tp = cm.ravel()
    axes[idx].set_xticks([0, 1])
    axes[idx].set_yticks([0, 1])
    axes[idx].set_xticklabels(['Benign', 'Injection'])
    axes[idx].set_yticklabels(['Benign', 'Injection'])
    axes[idx].set_xlabel(
        f'Predicted\nTP={tp}  TN={tn}  FP={fp}  FN={fn}',
        fontsize=8
    )
    axes[idx].set_ylabel('Actual')

for idx in range(len(eval_results), len(axes)):
    axes[idx].axis('off')

plt.tight_layout()
plt.savefig('confusion_matrices.png', dpi=150, bbox_inches='tight')
plt.show()

# ============================================================
# GRAPH 2 — ROC CURVES (all models on one chart)
# Academic value: standard evaluation graph for classifiers
# AUC quantifies overall discrimination ability
# ============================================================
linestyles = ['-', '--', '-.', ':', '-', '--', '-.']

fig, ax = plt.subplots(figsize=(10, 7))

for (name, info), ls in zip(eval_results.items(), linestyles):
    ax.plot(
        info['fpr'], info['tpr'],
        lw=2, linestyle=ls,
        label=f'{name} (AUC={info["AUC"]:.4f})'
    )

ax.plot([0, 1], [0, 1], 'k--', lw=1.5,
        label='Random Classifier (AUC=0.50)')
ax.set_xlim([0.0, 1.0])
ax.set_ylim([0.0, 1.02])
ax.set_xlabel('False Positive Rate', fontsize=12)
ax.set_ylabel('True Positive Rate', fontsize=12)
ax.set_title('ROC Curves — All Models',
             fontsize=13, fontweight='bold')
ax.legend(loc='lower right', fontsize=9)
ax.grid(alpha=0.3)

plt.tight_layout()
plt.savefig('roc_curves.png', dpi=150, bbox_inches='tight')
plt.show()

# ============================================================
# GRAPH 3 — MODEL COMPARISON BAR CHART
# Academic value: single chart comparing all models
# across all metrics — suitable for results section
# ============================================================
metrics     = ['Accuracy', 'Precision', 'Recall', 'F1', 'AUC']
model_names = list(eval_results.keys())
x           = np.arange(len(model_names))
width       = 0.15

fig, ax = plt.subplots(figsize=(16, 6))

for i, metric in enumerate(metrics):
    scores = [eval_results[m][metric] for m in model_names]
    ax.bar(x + i * width, scores, width,
           label=metric, edgecolor='black',
           lw=0.5, alpha=0.85)

ax.set_xlabel('Model', fontsize=12)
ax.set_ylabel('Score', fontsize=12)
ax.set_title('Model Performance Comparison — All Metrics',
             fontsize=13, fontweight='bold')
ax.set_xticks(x + width * 2)
ax.set_xticklabels(model_names, rotation=20,
                    ha='right', fontsize=9)
ax.legend(fontsize=10)
ax.set_ylim(0.75, 1.05)
ax.axhline(y=0.95, color='gray', linestyle='--',
           alpha=0.5, label='0.95 reference line')
ax.grid(axis='y', alpha=0.3)

plt.tight_layout()
plt.savefig('model_comparison.png', dpi=150, bbox_inches='tight')
plt.show()

# IDENTIFY CANDIDATES FOR THRESHOLD STEP
best_by_f1     = comparison_df.iloc[0]['Model']
best_by_recall = comparison_df.sort_values(
    'Recall', ascending=False
).iloc[0]['Model']

if best_by_f1 == best_by_recall:
    best_by_recall = comparison_df.sort_values(
        'Recall', ascending=False
    ).iloc[1]['Model']

print('\nSUMMARY')
print('=' * 55)
print(f'  Best model by F1     : {best_by_f1}')
print(f'  Best model by Recall : {best_by_recall}')
print(f'\n  Proceed to Step 7B: Threshold Optimization')
print(f'  Candidates: {best_by_f1} and {best_by_recall}')
print(f'\nSaved graphs:')
print(f'  confusion_matrices.png')
print(f'  roc_curves.png')
print(f'  model_comparison.png')


# ============================================================
# STEP 7B - THRESHOLD OPTIMIZATION
# ============================================================


# STEP 7B — THRESHOLD OPTIMIZATION
from sklearn.metrics import (
    precision_score, recall_score, f1_score
)
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings('ignore')

# PART 1 — DEFINE MODELS FOR THRESHOLD ANALYSIS
best_by_f1     = comparison_df.iloc[0]['Model']
best_by_recall = comparison_df.sort_values(
    'Recall', ascending=False
).iloc[0]['Model']

if best_by_f1 == best_by_recall:
    best_by_recall = comparison_df.sort_values(
        'Recall', ascending=False
    ).iloc[1]['Model']

models_for_threshold = {
    best_by_f1    : eval_results[best_by_f1]['model'],
    best_by_recall: eval_results[best_by_recall]['model']
}

print('THRESHOLD OPTIMIZATION')
print('=' * 65)
print(f'  Model selected for best F1     : {best_by_f1}')
print(f'  Model selected for best Recall : {best_by_recall}')
print()
print(f'  Both models will be evaluated across all thresholds.')
print(f'  The model with fewest missed attacks will be')
print(f'  selected for the security pipeline.')

# PART 2 — THRESHOLD ANALYSIS
thresholds_range  = np.arange(0.10, 0.91, 0.05)
threshold_summary = {}

for model_name, model_obj in models_for_threshold.items():
    y_proba_model     = model_obj.predict_proba(X_test_tfidf)[:, 1]
    threshold_results = []

    for thresh in thresholds_range:
        y_pred_t = (y_proba_model >= thresh).astype(int)

        prec = precision_score(y_test, y_pred_t, zero_division=0)
        rec  = recall_score(y_test, y_pred_t, zero_division=0)
        f1   = f1_score(y_test, y_pred_t, zero_division=0)
        tn   = int(((y_test == 0) & (y_pred_t == 0)).sum())
        fp   = int(((y_test == 0) & (y_pred_t == 1)).sum())
        fn   = int(((y_test == 1) & (y_pred_t == 0)).sum())
        tp   = int(((y_test == 1) & (y_pred_t == 1)).sum())

        threshold_results.append({
            'Threshold': round(thresh, 2),
            'Precision': round(prec, 4),
            'Recall'   : round(rec,  4),
            'F1'       : round(f1,   4),
            'TP': tp, 'TN': tn, 'FP': fp, 'FN': fn
        })

    tdf = pd.DataFrame(threshold_results)
    threshold_summary[model_name] = tdf

    print(f'\nTHRESHOLD TABLE: {model_name}')
    print('=' * 72)
    print(f'{"Threshold":>10} {"Precision":>10} {"Recall":>8} '
          f'{"F1":>8} {"TP":>5} {"TN":>5} '
          f'{"FP":>5} {"FN":>5} {"Note":<15}')
    print('-' * 72)

    for _, row in tdf.iterrows():
        note = 'high recall' if row['Recall'] >= 0.99 else ''
        note = 'default'     if row['Threshold'] == 0.50 else note
        print(f'{row["Threshold"]:>10.2f} {row["Precision"]:>10.4f} '
              f'{row["Recall"]:>8.4f} {row["F1"]:>8.4f} '
              f'{row["TP"]:>5} {row["TN"]:>5} '
              f'{row["FP"]:>5} {row["FN"]:>5}  {note:<15}')

# ============================================================
# GRAPH 1 — PRECISION RECALL F1 vs THRESHOLD
# ============================================================
fig, axes = plt.subplots(1, 2, figsize=(16, 5))
fig.suptitle('Precision, Recall and F1 vs Decision Threshold',
             fontsize=13, fontweight='bold')

for idx, (model_name, tdf) in enumerate(
        threshold_summary.items()):

    axes[idx].plot(tdf['Threshold'], tdf['Precision'],
                   'o--', lw=2, label='Precision')
    axes[idx].plot(tdf['Threshold'], tdf['Recall'],
                   's-', lw=2, label='Recall')
    axes[idx].plot(tdf['Threshold'], tdf['F1'],
                   '^-', lw=2, label='F1')
    axes[idx].axvline(x=0.5, color='gray', linestyle=':',
                       label='Default threshold = 0.5')
    axes[idx].set_xlabel('Decision Threshold', fontsize=11)
    axes[idx].set_ylabel('Score', fontsize=11)
    axes[idx].set_title(model_name, fontweight='bold', fontsize=11)
    axes[idx].legend(fontsize=9)
    axes[idx].grid(alpha=0.3)
    axes[idx].set_ylim(0, 1.05)
    axes[idx].set_xlim(0.05, 0.95)

plt.tight_layout()
plt.savefig('threshold_metrics.png', dpi=150, bbox_inches='tight')
plt.show()

# ============================================================
# GRAPH 2 — FALSE NEGATIVES vs FALSE POSITIVES vs THRESHOLD
# ============================================================
fig, axes = plt.subplots(1, 2, figsize=(16, 5))
fig.suptitle(
    'False Negatives vs False Positives vs Decision Threshold\n'
    'FN = Missed Attacks (critical)   '
    'FP = Benign Prompts Blocked',
    fontsize=12, fontweight='bold'
)

for idx, (model_name, tdf) in enumerate(
        threshold_summary.items()):

    axes[idx].plot(tdf['Threshold'], tdf['FN'],
                   'o-', lw=2,
                   label='False Negatives (missed attacks)')
    axes[idx].plot(tdf['Threshold'], tdf['FP'],
                   's--', lw=2,
                   label='False Positives (blocked benign)')
    axes[idx].axvline(x=0.5, color='gray', linestyle=':',
                       label='Default threshold = 0.5')
    axes[idx].set_xlabel('Decision Threshold', fontsize=11)
    axes[idx].set_ylabel('Count', fontsize=11)
    axes[idx].set_title(model_name, fontweight='bold', fontsize=11)
    axes[idx].legend(fontsize=9)
    axes[idx].grid(alpha=0.3)
    axes[idx].set_xlim(0.05, 0.95)

plt.tight_layout()
plt.savefig('threshold_fn_fp.png', dpi=150, bbox_inches='tight')
plt.show()

# PART 3 — OPTIMAL THRESHOLD PER MODEL
print('\nOPTIMAL THRESHOLD ANALYSIS')
print('=' * 55)

optimal_summary = {}

for model_name, tdf in threshold_summary.items():
    high_recall_df = tdf[tdf['Recall'] >= 0.99]

    if len(high_recall_df) > 0:
        optimal_row = high_recall_df.loc[
            high_recall_df['Precision'].idxmax()
        ]
    else:
        optimal_row = tdf.loc[tdf['F1'].idxmax()]

    optimal_summary[model_name] = {
        'threshold': optimal_row['Threshold'],
        'precision': optimal_row['Precision'],
        'recall'   : optimal_row['Recall'],
        'f1'       : optimal_row['F1'],
        'FN'       : optimal_row['FN'],
        'FP'       : optimal_row['FP']
    }

    print(f'\n  {model_name}')
    print(f'  Optimal Threshold : {optimal_row["Threshold"]}')
    print(f'  Precision         : {optimal_row["Precision"]:.4f}')
    print(f'  Recall            : {optimal_row["Recall"]:.4f}')
    print(f'  F1                : {optimal_row["F1"]:.4f}')
    print(f'  False Negatives   : {int(optimal_row["FN"])}  <- missed attacks')
    print(f'  False Positives   : {int(optimal_row["FP"])}  <- blocked benign')

# PART 4 — SIDE BY SIDE COMPARISON
print('\nMODEL COMPARISON AT OPTIMAL THRESHOLD')
print('=' * 65)

names = list(optimal_summary.keys())
print(f'{"Metric":<25} {names[0]:>18} {names[1]:>18}')
print('-' * 65)

metrics_to_compare = [
    ('Threshold',             'threshold'),
    ('Precision',             'precision'),
    ('Recall',                'recall'),
    ('F1',                    'f1'),
    ('False Negatives (FN)',  'FN'),
    ('False Positives (FP)',  'FP')
]

for label, key in metrics_to_compare:
    v1 = optimal_summary[names[0]][key]
    v2 = optimal_summary[names[1]][key]
    if isinstance(v1, float):
        print(f'{label:<25} {v1:>18.4f} {v2:>18.4f}')
    else:
        print(f'{label:<25} {str(v1):>18} {str(v2):>18}')

# PART 5 — FINAL MODEL SELECTION
fn_scores        = {n: optimal_summary[n]['FN'] for n in names}
final_model_name = min(fn_scores, key=fn_scores.get)
final_threshold  = optimal_summary[final_model_name]['threshold']
final_model      = eval_results[final_model_name]['model']

print('\nFINAL MODEL SELECTION FOR SECURITY PIPELINE')
print('=' * 55)
print(f'  Selected model    : {final_model_name}')
print(f'  Selected threshold: {final_threshold}')
print(f'  Precision         : {optimal_summary[final_model_name]["precision"]:.4f}')
print(f'  Recall            : {optimal_summary[final_model_name]["recall"]:.4f}')
print(f'  F1                : {optimal_summary[final_model_name]["f1"]:.4f}')
print(f'  Missed attacks    : {int(optimal_summary[final_model_name]["FN"])}')
print(f'  Blocked benign    : {int(optimal_summary[final_model_name]["FP"])}')
print(f'\n  Selection reason:')
print(f'  The model with the fewest missed attacks')
print(f'  is selected for the security pipeline.')
print(f'  A missed injection attack that reaches the')
print(f'  LLM is more dangerous than a legitimate')
print(f'  prompt being blocked by mistake.')
print(f'\nSaved graphs:')
print(f'  threshold_metrics.png')
print(f'  threshold_fn_fp.png')
print(f'\nVariables set for Step 8:')
print(f'  final_model     = {final_model_name}')
print(f'  final_threshold = {final_threshold}')




# ============================================================
# STEP 8 - SAVE MODEL FOR RUN.PY
# ============================================================

# FINAL CELL — Save model for run.py
# Replace your previous save cell with this version
# This cell is self-contained and safe to run independently

import joblib
import json
import os

# ============================================================
# SAFETY CHECK — rebuild final_model if not defined
# This handles the case where Step 7B cell had an error
# or was not run before this cell
# ============================================================

def _get_final_model():
    """
    Returns final_model, final_model_name, final_threshold.
    Tries to use variables from Step 7B first.
    If not available, rebuilds from eval_results.
    """
    # Case 1 — Step 7B ran successfully
    # All variables are already in notebook memory
    try:
        fm   = final_model
        fmn  = final_model_name
        ft   = final_threshold
        print('Using final_model from Step 7B.')
        return fm, fmn, ft, True
    except NameError:
        pass

    # Case 2 — Step 7B did not run or had an error
    # Rebuild from eval_results and comparison_df
    print('final_model not found — rebuilding from eval_results...')

    try:
        # Use best model by F1 from comparison table
        best  = comparison_df.iloc[0]['Model']
        model = eval_results[best]['model']

        # Find optimal threshold for this model
        import numpy as np
        from sklearn.metrics import precision_score, recall_score, f1_score

        y_proba = model.predict_proba(X_test_tfidf)[:, 1]
        thresholds_range = np.arange(0.10, 0.91, 0.05)
        best_thresh = 0.50
        best_fn     = 9999

        for thresh in thresholds_range:
            y_pred_t = (y_proba >= thresh).astype(int)
            rec = recall_score(y_test, y_pred_t, zero_division=0)
            fn  = int(((y_test == 1) & (y_pred_t == 0)).sum())
            if rec >= 0.99 and fn < best_fn:
                best_fn     = fn
                best_thresh = thresh

        print(f'Rebuilt — model: {best}, threshold: {best_thresh}')
        return model, best, best_thresh, False

    except NameError as e:
        print(f'ERROR: Cannot rebuild. {e}')
        print('Please run cells in order: Step 7 then Step 7B')
        return None, None, None, False

# ============================================================
# GET FINAL MODEL
# ============================================================
_fm, _fmn, _ft, _from_7b = _get_final_model()

if _fm is None:
    print('SAVE FAILED: final_model could not be determined.')
    print('Run your notebook cells in this order:')
    print('  Cell 9  (Step 4 — Feature Engineering)')
    print('  Cell 12 (Step 5 — Model Training)')
    print('  Cell 14 (Step 6A — Cross Validation)')
    print('  Cell 17 (Step 6B — Hyperparameter Tuning)')
    print('  Cell 20 (Step 7 — Model Evaluation)')
    print('  Cell 22 (Step 7B — Threshold Optimization)')
    print('  This cell (Save)')

else:
    # ============================================================
    # SAVE MODEL AND VECTORIZER
    # ============================================================
    os.makedirs('models', exist_ok=True)

    joblib.dump(_fm,              'models/random_forest_model.pkl')
    joblib.dump(tfidf_vectorizer, 'models/tfidf_vectorizer.pkl')

    # ============================================================
    # BUILD CONFIG
    # ============================================================
    import numpy as np
    from sklearn.metrics import (
        precision_score, recall_score, f1_score
    )

    # Compute metrics at chosen threshold
    _y_proba = _fm.predict_proba(X_test_tfidf)[:, 1]
    _y_pred  = (_y_proba >= _ft).astype(int)
    _prec    = precision_score(y_test, _y_pred, zero_division=0)
    _rec     = recall_score(y_test, _y_pred, zero_division=0)
    _f1      = f1_score(y_test, _y_pred, zero_division=0)
    _fn      = int(((y_test == 1) & (_y_pred == 0)).sum())
    _fp      = int(((y_test == 0) & (_y_pred == 1)).sum())

    config = {
        'model_name'      : _fmn,
        'threshold'       : float(_ft),
        'model_file'      : 'models/random_forest_model.pkl',
        'vectorizer_file' : 'models/tfidf_vectorizer.pkl',
        'train_size'      : int(len(X_train)),
        'test_size'       : int(len(X_test)),
        'vocab_size'      : int(len(tfidf_vectorizer.vocabulary_)),
        'f1_score'        : round(float(_f1),   4),
        'recall'          : round(float(_rec),  4),
        'precision'       : round(float(_prec), 4),
        'fn'              : _fn,
        'fp'              : _fp,
    }

    with open('models/config.json', 'w') as _f:
        json.dump(config, _f, indent=2)

    # ============================================================
    # PRINT SUMMARY
    # ============================================================
    print('MODEL SAVED SUCCESSFULLY')
    print('=' * 45)
    print(f'  Model      : {config["model_name"]}')
    print(f'  Threshold  : {config["threshold"]}')
    print(f'  F1 Score   : {config["f1_score"]}')
    print(f'  Recall     : {config["recall"]}')
    print(f'  Precision  : {config["precision"]}')
    print(f'  FN (missed): {config["fn"]}')
    print(f'  FP (blocked): {config["fp"]}')
    print(f'  Vocab size : {config["vocab_size"]}')
    print(f'  Train size : {config["train_size"]}')
    print(f'  Test size  : {config["test_size"]}')
    print(f'  Saved to   : models/random_forest_model.pkl')
    print(f'  Vectorizer : models/tfidf_vectorizer.pkl')
    print(f'  Config     : models/config.json')
    print()
    print('run.py can now load this model.')
    print('Run: python run.py --mode demo')




