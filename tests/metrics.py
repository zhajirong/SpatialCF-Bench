"""Metric definitions used by the paired spatial-bias evaluation."""
from __future__ import annotations


def ratio(numerator: int, denominator: int) -> dict:
    if not 0 <= numerator <= denominator:
        raise ValueError(f"Invalid metric counts: {numerator}/{denominator}")
    return {"value": numerator / denominator if denominator else None,
            "numerator": numerator, "denominator": denominator}


def compute_metrics(records: list[dict]) -> dict:
    """Compute the 11 benchmark metrics from normalized pair-run records.

    Required keys per row: O_correct, CF_correct, O_valid, CF_valid, T_valid,
    is_flip, O_answer, CF_answer, O_prediction, CF_prediction, T_prediction.
    """
    n = len(records)
    original = [r for r in records if r["O_valid"] and r["O_correct"]]
    counterfactual = [r for r in records if r["CF_valid"] and r["CF_correct"]]
    acc_o = ratio(len(original), n)
    acc_cf = ratio(len(counterfactual), n)
    pair = ratio(sum(r["O_valid"] and r["CF_valid"] and r["O_correct"] and r["CF_correct"] for r in records), n)
    mean = ratio(len(original) + len(counterfactual), 2 * n)

    flip = [r for r in records if r["is_flip"] and r["O_valid"] and r["CF_valid"] and r["T_valid"] and r["O_correct"]]
    prior = [r for r in flip if r["CF_prediction"] == r["O_answer"]]
    language = [r for r in flip if r["CF_prediction"] == r["T_prediction"] and r["CF_prediction"] != r["CF_answer"]]
    bias_union = [r for r in flip if r in prior or r in language]
    cf_errors = [r for r in flip if not r["CF_correct"]]
    non_bias = [r for r in cf_errors if r not in bias_union]

    lpd_population = [r for r in records if r["is_flip"] and r["O_valid"] and r["O_correct"]]
    lpd = [r for r in lpd_population if r["T_valid"] and r["T_prediction"] == r["O_answer"]]
    tor_population = [r for r in lpd_population if r["T_valid"] and r["T_prediction"] != r["CF_answer"]]
    tor = [r for r in tor_population if r["CF_valid"] and r["CF_prediction"] == r["T_prediction"]]
    metrics = {
        "Acc_O": acc_o, "Acc_CF": acc_cf, "PairAcc": pair, "meanAcc": mean,
        "PRR": ratio(len(prior), len(flip)), "LBR": ratio(len(language), len(flip)),
        "BR": ratio(len(bias_union), len(flip)), "CER": ratio(len(cf_errors), len(flip)),
        "NBER": ratio(len(non_bias), len(flip)), "LPD": ratio(len(lpd), len(lpd_population)),
        "TOR": ratio(len(tor), len(tor_population)),
    }
    assert metrics["CER"]["numerator"] == metrics["BR"]["numerator"] + metrics["NBER"]["numerator"]
    assert metrics["PRR"]["numerator"] <= metrics["BR"]["numerator"]
    assert metrics["LBR"]["numerator"] <= metrics["BR"]["numerator"]
    return metrics
