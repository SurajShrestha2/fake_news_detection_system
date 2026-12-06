# ML Contract

This file is the agreement between ML, Backend and Frontend.
The JSON shapes below do not change without telling everyone.

## Label rule
- 0 = FAKE
- 1 = REAL
- The raw WELFake file has these backwards, so ML flips them once in prepare_welfake.py.

## 1. Preprocess (Sprint 1)
Function: `preprocess_text(text)` in `ml/preprocess.py`

Input: a string (the article text)

Output:
```json
{
  "raw_text": "original article text",
  "cleaned_text": "lowercase text with no urls and stopwords"
}
```
Backend saves both values in the database when an article is submitted.

## 2. Predict (Sprint 2)
Function: `predict_article(title, text)` in `ml/interface.py`

Output:
```json
{
  "label": 0,
  "label_name": "FAKE",
  "probability_real": 0.12,
  "model_name": "tfidf_logreg"
}
```

## 3. Uncertainty (Sprint 3)
Same as predict, with these extra fields:
```json
{
  "uncertainty_low": 0.05,
  "uncertainty_high": 0.20,
  "state_code": "HIGH_RISK_FLAGGED",
  "implication_text": "This article is likely fake."
}
```
state_code can only be one of:
- VERIFIED_LOW_RISK
- UNCERTAIN_REVIEW
- HIGH_RISK_FLAGGED

## 4. Explain (Sprint 4)
Function: `explain_article(title, text)` in `ml/interface.py`

Output:
```json
{
  "method": "top_terms",
  "top_terms": [
    {"term": "shocking", "weight": -0.42},
    {"term": "government", "weight": 0.31}
  ]
}
```
If the article has no usable words, method is "stylometric" and the output is:
```json
{
  "method": "stylometric",
  "features": {
    "caps_ratio": 0.15,
    "punctuation_density": 0.08,
    "avg_sentence_length": 21.5
  }
}
```

## Rules
- Minimum article length is 50 words.
- Backend and Frontend can use the stub functions in interface.py until the real model is ready.