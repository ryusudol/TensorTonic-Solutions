import torch


def precision_recall_f1(predicted: torch.Tensor, truth: torch.Tensor) -> dict:
    hits = (predicted & truth).sum().item()
    predicted_true, truth_true = predicted.sum().item(), truth.sum().item()
    P = hits / predicted_true if predicted_true > 0.0 else 0.0
    R = hits / truth_true if truth_true > 0.0 else 0.0
    return {
        "precision": P,
        "recall": R,
        "f1": 2 * hits / (predicted_true + truth_true) if hits > 0.0 else 0.0,
    }