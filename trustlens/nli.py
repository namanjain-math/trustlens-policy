"""Compare one passage with a claim. All models are loaded explicitly."""

import re

MODEL = "typeform/distilbert-base-uncased-mnli"
LABELS = {"entailment", "contradiction", "neutral"}


def load_nli():
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL, use_safetensors=True)
    model.eval()
    return tokenizer, model


def label_scores(id_to_label, scores):
    # Read the order from the model. Other classifiers may use another order.
    result = {}
    for i, score in enumerate(scores):
        label = id_to_label[i].lower()
        result[label] = float(score)
    if set(result) != LABELS or len(scores) != 3:
        raise ValueError("Unexpected model labels. Check model.config.id2label.")
    return result


def classify(premise, hypothesis, tokenizer, model):
    """Return the predicted label and all three softmax scores for one pair."""
    import torch

    if not premise.strip() or not hypothesis.strip():
        raise ValueError("Supply both evidence and a claim.")
    inputs = tokenizer(premise, hypothesis, return_tensors="pt", truncation=False)
    if inputs["input_ids"].shape[1] > model.config.max_position_embeddings:
        raise ValueError("Choose a shorter passage so no evidence is silently cut off.")
    with torch.inference_mode():
        logits = model(**inputs).logits[0]
        scores = torch.softmax(logits, dim=-1).tolist()
    table = label_scores(model.config.id2label, scores)
    winner = max(table, key=table.get)
    return winner, table


def sample_stipend(text):
    """Read exactly one positive monthly amount in the fictional demo template.

    This deliberately handles only the starter's one-sentence wording.
    For a real policy, review exceptions, dates and eligibility separately.
    """
    # Skip the first page heading, then isolate the first sentence.
    body = text.split(" Stipend and duration ", 1)[-1]
    sentence, period, rest = body.partition(".")
    if not period or "stipend" in rest.lower():
        return None
    pattern = (
        r"Interns receive a monthly stipend of INR ([1-9][0-9]{0,2}(?:,[0-9]{3})+|[1-9][0-9]*)"
    )
    match = re.fullmatch(pattern, sentence.strip())
    if not match or (rest and not rest[0].isspace()):
        return None
    return int(match.group(1).replace(",", ""))


def compare_amount(text, amount):
    """Check an exact monthly amount under the same policy and scope."""
    value = sample_stipend(text)
    if value is None:
        return "review"
    return "entailment" if value == amount else "contradiction"
