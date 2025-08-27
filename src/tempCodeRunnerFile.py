import pandas as pd
from feature_extractor import extract_features

log = pd.read_csv("data/algo_performance_log.csv")

features = []
labels = []

for fname in log['filename'].unique():
    subset = log[log['filename'] == fname]
    best_algo = subset.sort_values("time_ms").iloc[0]['algorithm']
    feats = extract_features(fname)
    features.append(feats)
    labels.append(best_algo)

X = pd.DataFrame(features, columns=['size', 'unique_ratio', 'sortedness'])
y = pd.Series(labels)

X.to_csv("data/X.csv", index=False)
y.to_csv("data/y.csv", index=False)
