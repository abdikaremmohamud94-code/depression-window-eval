"""TF-IDF reference classifier and text ablation (Experiment E3).

Usage:
    python src/tfidf_baseline.py --data /path/to/MultiModalDataset

Reads every timeline.txt under --data, labels users from the folder path
('positive' / 'negative'), builds 5 contiguous folds (users sorted by id,
one fifth of each class per fold) and reports precision, recall, F1 and AUC
for three text conditions: full, no_diag, no_diag_period.
"""
import argparse, glob, json, os, re
import numpy as np, pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score

URL = re.compile(r'https?://\S+|www\.\S+'); MENTION = re.compile(r'@\w+')
DIAG = re.compile(r'\b(depress\w*|diagnos\w*|anxiety|anxious|mental\w*|disorder\w*|bipolar|ptsd|ocd|adhd|'
                  r'therap\w*|psychiatr\w*|antidepress\w*|ssri\w*|prozac|zoloft|lexapro|meds|medication\w*|suicid\w*)\b', re.I)
PERIOD = re.compile(r'\b((19|20)\d\d|christmas|xmas|merry|santa|new\s*year\w*|nye|thanksgiving|halloween|'
                    r'trump|obama|hillary|clinton|president\w*|election\w*|inauguration|brexit)\b', re.I)

def read_timeline(path):
    out = []
    with open(path, encoding='utf-8', errors='ignore') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line).get('text', ''))
            except Exception:
                out.append(line)
    return out

def clean(t):
    return MENTION.sub(' ', URL.sub(' ', t))

def build(tweets, mode):
    out = []
    for t in tweets:
        t = clean(t)
        if mode in ('no_diag', 'no_diag_period') and DIAG.search(t):
            continue                      # drop tweets that state a diagnosis
        if mode == 'no_diag_period':
            t = PERIOD.sub(' ', t)        # remove period-specific words
        out.append(t)
    return ' '.join(out)

def make_folds(df, k=5):
    df = df.sort_values('user').reset_index(drop=True)
    df['fold'] = -1
    for y in (0, 1):
        for i, part in enumerate(np.array_split(df.index[df.label == y], k)):
            df.loc[part, 'fold'] = i
    return df

def evaluate(df, col):
    res = []
    for k in range(5):
        tr, te = df[df.fold != k], df[df.fold == k]
        vec = TfidfVectorizer(max_features=50000, lowercase=True)
        clf = LogisticRegression(max_iter=1000).fit(vec.fit_transform(tr[col]), tr.label)
        p = clf.predict_proba(vec.transform(te[col]))[:, 1]
        yhat = (p >= 0.5).astype(int)
        res.append([precision_score(te.label, yhat), recall_score(te.label, yhat),
                    f1_score(te.label, yhat), roc_auc_score(te.label, p)])
    return np.array(res)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True)
    a = ap.parse_args()
    rows = []
    for p in glob.glob(os.path.join(a.data, '**', 'timeline.txt'), recursive=True):
        low = p.lower()
        y = 1 if 'positive' in low else 0 if 'negative' in low else None
        if y is None:
            continue
        rows.append((os.path.basename(os.path.dirname(p)), y, read_timeline(p)))
    df = pd.DataFrame(rows, columns=['user', 'label', 'tweets'])
    print(df.label.value_counts().to_string())
    for mode in ('full', 'no_diag', 'no_diag_period'):
        df[mode] = df.tweets.map(lambda ts, m=mode: build(ts, m))
    df = make_folds(df)
    for mode in ('full', 'no_diag', 'no_diag_period'):
        r = evaluate(df, mode)
        m, s = r.mean(0), r.std(0)
        print(f'{mode:15s} P {m[0]:.3f}+-{s[0]:.3f}  R {m[1]:.3f}+-{s[1]:.3f}  '
              f'F1 {m[2]:.3f}+-{s[2]:.3f}  AUC {m[3]:.3f}+-{s[3]:.3f}')

if __name__ == '__main__':
    main()
