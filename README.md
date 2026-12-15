# Phishing URL Detector

Paste in a link and the app estimates how likely it is to be phishing. It only reads the text of the URL and never opens it.

## Results

Tested on 39,995 URLs from websites that do not appear in the training data:

| Metric | Score |
|---|---|
| Accuracy | 87.3% |
| Precision | 89.6% |
| Recall | 84.3% |
| Safe links wrongly flagged | 9.7% |
| Links caught from the OpenPhish live feed (160 URLs) | 60.0% |

## How it works

A logistic regression model scores patterns of 3 to 5 characters in the URL. The scheme and `www.` are removed first, because in the training data they reflect how each source was collected and not whether a link is safe.

The first version was trained on URLs generated from templates and scored above 98% on more of the same. On real URLs it did little better than chance, so it was rebuilt on real data with a split that keeps each website in either train or test, never both.

## Limits

* It misses some new phishing sites, especially ones on normal looking domains or free hosting.
* It is unsure about some real login and profile pages, so the app has a "Not sure" result.
* It does not check page content, domain age or reputation.

## Run it

```bash
pip install -r requirements.txt
streamlit run app.py
```

To retrain, put the files listed at the top of `train.py` in `data/`, then run `pip install -r requirements-train.txt` and `python train.py`.

Data: [ealvaradob/phishing-dataset](https://huggingface.co/datasets/ealvaradob/phishing-dataset), [Tranco](https://tranco-list.eu), [OpenPhish](https://github.com/openphish/public_feed).
