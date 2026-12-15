"""
Trains the phishing classifier on real URLs and saves model.pkl and metrics.json.

Data (downloaded separately into data/):
  urls.json       huggingface.co/datasets/ealvaradob/phishing-dataset
  top-1m.csv      tranco-list.eu, used as legitimate homepages
  openphish.txt   github.com/openphish/public_feed, only used as an extra test

Train and test never share a website, so the score reflects unseen sites.
"""
import json
import pickle

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline

from features import normalize, site

SEED = 42

urls = pd.DataFrame(json.load(open("data/urls.json")))
urls["url"] = urls["text"].astype(str).map(normalize)
urls["source"] = "dataset"
top = pd.read_csv("data/top-1m.csv", names=["rank", "url"]).head(100_000)
top = top.sample(40_000, random_state=SEED).assign(label=0, source="homepage")

urls = urls[urls.url.str.len() > 3].drop_duplicates("url")
urls["site"] = urls.url.map(site)
# At most 20 URLs per site so a few big sites cannot dominate.
urls = urls.sample(frac=1, random_state=SEED).groupby(["site", "label"]).head(20)
urls = pd.concat([urls[urls.label == 0].sample(60_000, random_state=SEED),
                  urls[urls.label == 1].sample(100_000, random_state=SEED)])
df = pd.concat([urls, top])[["url", "label", "source"]].drop_duplicates("url")
df["site"] = df.url.map(site)

train_i, test_i = next(GroupShuffleSplit(1, test_size=0.2, random_state=SEED)
                       .split(df, groups=df.site))
train, test = df.iloc[train_i], df.iloc[test_i]
assert not set(train.site) & set(test.site)

model = make_pipeline(
    TfidfVectorizer(analyzer="char", ngram_range=(3, 5), min_df=5,
                    max_features=150_000, sublinear_tf=True),
    LogisticRegression(C=8, max_iter=400, solver="liblinear"),
)
model.fit(train.url, train.label)

pred = model.predict(test.url)
home = (test.source == "homepage").values
feed = [normalize(u) for u in open("data/openphish.txt").read().split()]
feed = [u for u in feed if site(u) not in set(train.site)]
metrics = {
    "train_urls": len(train), "test_urls": len(test),
    "accuracy": accuracy_score(test.label, pred),
    "precision": precision_score(test.label, pred),
    "recall": recall_score(test.label, pred),
    "false_alarm_rate": float(pred[(test.label == 0).values].mean()),
    "false_alarm_rate_homepages": float(pred[home].mean()),
    "openphish_urls": len(feed),
    "openphish_caught": float(model.predict(feed).mean()),
}
metrics = {k: round(v, 4) for k, v in metrics.items()}
print(json.dumps(metrics, indent=2))
json.dump(metrics, open("metrics.json", "w"), indent=2)

# The vectorizer keeps no training URLs, only character patterns and weights.
pickle.dump(model, open("model.pkl", "wb"))
