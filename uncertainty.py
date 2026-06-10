import torch
from torch.nn import functional as F


def enable_mc_dropout(model):
    for module in model.modules():
        if module.__class__.__name__.startswith("Dropout"):
            module.train()


@torch.no_grad()
def mc_dropout_predict(model, inputs, passes: int = 30):
    """Return mean probabilities and epistemic variance from MC dropout."""
    model.eval()
    enable_mc_dropout(model)
    probs = []
    for _ in range(passes):
        logits = model(*inputs) if isinstance(inputs, tuple) else model(inputs)
        probs.append(F.softmax(logits, dim=-1))
    stack = torch.stack(probs, dim=0)
    return stack.mean(dim=0), stack.var(dim=0)


def selective_accuracy(y_true, y_pred, uncertainty, defer_rate: float = 0.10):
    keep = int(round((1.0 - defer_rate) * len(y_true)))
    order = torch.argsort(uncertainty)[:keep]
    return (y_true[order] == y_pred[order]).float().mean().item()
