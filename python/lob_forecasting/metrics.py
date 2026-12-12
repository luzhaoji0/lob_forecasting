"""Metrics of predictions against scaled targets, for the networks and the trees."""

import torch
from torch import Tensor


class RunningMetrics:
    """Running loss, correlation and sign accuracy over the entries with weight 1.

    Sign accuracy is the share of entries with a non-zero target whose prediction has the sign
    of the target.
    """

    def __init__(self, device: torch.device) -> None:
        self._sums = torch.zeros(9, dtype=torch.float64, device=device)

    def add(self, loss: Tensor, prediction: Tensor, target: Tensor, weight: Tensor) -> None:
        """Add the entries of one batch; `weight` is 1 for an entry that counts, else 0.

        All four tensors have the same shape.
        """
        loss, prediction, target, weight = (
            values.detach().double() for values in (loss, prediction, target, weight)
        )
        signed = weight * (target != 0)
        agree = signed * (prediction.sign() == target.sign())
        terms = [
            weight,
            weight * loss,
            weight * prediction,
            weight * target,
            weight * prediction * prediction,
            weight * target * target,
            weight * prediction * target,
            signed,
            agree,
        ]
        self._sums += torch.stack([term.sum() for term in terms])

    def result(self) -> dict[str, float]:
        """Return `loss`, `correlation` and `sign_accuracy` so far; NaN where one is undefined."""
        count, loss, p, t, pp, tt, pt, signed, agree = self._sums.tolist()
        nan = float("nan")
        if count == 0:
            return {"loss": nan, "correlation": nan, "sign_accuracy": nan}
        covariance = pt / count - p / count * t / count
        variances = (pp / count - (p / count) ** 2) * (tt / count - (t / count) ** 2)
        return {
            "loss": loss / count,
            "correlation": covariance / variances**0.5 if variances > 0 else nan,
            "sign_accuracy": agree / signed if signed > 0 else nan,
        }
