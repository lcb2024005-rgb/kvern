"""Medians with an honest range around them."""

import random
from statistics import median


def bootstrap(samples: list[float], rounds: int = 2000, seed: int = 0) -> list[float]:
    """A 95% confidence interval of the median: how it varies when the samples are redrawn.

    With fewer than five samples it says little, so there is none.
    """
    if len(samples) < 5:
        return []
    rng = random.Random(seed)
    medians = sorted(median(rng.choices(samples, k=len(samples))) for _ in range(rounds))
    return [medians[int(0.025 * rounds)], medians[int(0.975 * rounds) - 1]]


def summarize(samples: list[float]) -> dict:
    return {
        "median": median(samples),
        "ci95": bootstrap(samples),
        "min": min(samples),
        "max": max(samples),
        "samples": samples,
    }


def ratio(numerators: list[float], denominators: list[float]) -> dict:
    """Compare two modes that took turns, repeat by repeat.

    When the machine slows down, both numbers of a repeat suffer, and their ratio hardly does.
    """
    return summarize([a / b for a, b in zip(numerators, denominators, strict=True)])


def show(summary: dict, digits: int = 1) -> str:
    text = f"{summary['median']:.{digits}f}"
    if summary["ci95"]:
        text += " [{:.{d}f}, {:.{d}f}]".format(*summary["ci95"], d=digits)
    return text
