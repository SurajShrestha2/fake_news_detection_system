# This file is the entry point for the ML part.
# Right now the functions return fake (dummy) answers
# so Backend and Frontend can build without waiting for the model.
# In Sprint 2 I will replace the dummy answers with the real model.

FAKE = 0
REAL = 1


def predict_article(title, text):
    # dummy answer for now
    return {
        "label": FAKE,
        "label_name": "FAKE",
        "probability_real": 0.12,
        "model_name": "dummy_model",
    }


def explain_article(title, text):
    # dummy answer for now
    return {
        "method": "top_terms",
        "top_terms": [
            {"term": "shocking", "weight": -0.42},
            {"term": "government", "weight": 0.31},
        ],
    }