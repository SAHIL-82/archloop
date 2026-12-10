"""Pure functions comparing predicted with measured cycles per element."""
import math

SAME_BAND = 0.05      # speedups within 5% of 1.0 count as "same"
L2_ESTIMATE = 32.0    # bytes/cycle, the profiles' l2_bytes_per_cycle
L2_TOLERANCE = 0.15


def error_pct(predicted: float, measured: float) -> float:
    return 100.0 * (predicted - measured) / measured


def mape(pairs) -> float:
    """pairs of (predicted, measured)."""
    pairs = list(pairs)
    if not pairs:
        return None
    return sum(abs(error_pct(p, m)) for p, m in pairs) / len(pairs)


def kendall_tau(x, y) -> float:
    """Tau-b: rank correlation with ties accounted for. None if either side is constant."""
    if len(x) != len(y):
        raise ValueError("series differ in length")
    concordant = discordant = ties_x = ties_y = 0
    for i in range(len(x)):
        for j in range(i + 1, len(x)):
            dx, dy = x[i] - x[j], y[i] - y[j]
            if math.isclose(x[i], x[j], rel_tol=1e-9):
                dx = 0
            if math.isclose(y[i], y[j], rel_tol=1e-9):
                dy = 0
            if dx == 0 and dy == 0:
                continue
            if dx == 0:
                ties_x += 1
            elif dy == 0:
                ties_y += 1
            elif (dx > 0) == (dy > 0):
                concordant += 1
            else:
                discordant += 1
    scale = math.sqrt((concordant + discordant + ties_x) * (concordant + discordant + ties_y))
    return (concordant - discordant) / scale if scale else None


def direction(speedup: float) -> str:
    if speedup > 1 + SAME_BAND:
        return "faster"
    return "slower" if speedup < 1 / (1 + SAME_BAND) else "same"


def compare_pair(baseline: dict, optimized: dict) -> dict:
    """Each side: {"predicted": cycles/element, "measured": cycles/element}."""
    predicted = baseline["predicted"] / optimized["predicted"]
    measured = baseline["measured"] / optimized["measured"]
    return {"predicted_speedup": predicted, "measured_speedup": measured,
            "speedup_error_pct": error_pct(predicted, measured),
            "predicted": direction(predicted), "measured": direction(measured),
            "agrees": direction(predicted) == direction(measured)}


def l2_hint(measured_cpe: float, l1_cpe: float = None, bytes_per_element: int = 8,
            estimate: float = L2_ESTIMATE) -> dict:
    """What an L2-resident streaming kernel achieved. It can only bound the link from below."""
    achieved = bytes_per_element / measured_cpe
    l1_limited = l1_cpe is not None and measured_cpe <= l1_cpe * 1.10
    differs = abs(achieved / estimate - 1) > L2_TOLERANCE
    if l1_limited:
        advice = (f"L2 run is as fast as the L1 run, so L2 is not the limit: bandwidth is at least "
                  f"{achieved:.0f} B/cycle" + (f", above the {estimate:.0f} B/cycle estimate" if differs else ""))
    elif differs:
        advice = f"consider l2_bytes_per_cycle = {achieved:.0f} (estimate is {estimate:.0f})"
    else:
        advice = f"within {L2_TOLERANCE:.0%} of the {estimate:.0f} B/cycle estimate"
    return {"achieved_bytes_per_cycle": achieved, "estimate": estimate, "l1_limited": l1_limited,
            "update_suggested": differs and not (l1_limited and achieved < estimate), "advice": advice}


def summarize(rows: list) -> dict:
    """rows: dicts with name, group, pair, predicted, simulated, cyclone, measured (cycles/element)."""
    l1 = [r for r in rows if r["group"] == "l1_compute"]
    pairs = {}
    for r in rows:
        if r.get("pair"):
            pairs.setdefault(r["pair"][0], {})[r["pair"][1]] = r
    compared = {key: compare_pair(v["baseline"], v["optimized"])
                for key, v in pairs.items() if len(v) == 2}
    by_name = {r["name"]: r for r in rows}
    hint = None
    if "dot_k8_l2" in by_name:
        in_l1 = by_name.get("dot_k8_l1")
        hint = l2_hint(by_name["dot_k8_l2"]["measured"], in_l1["measured"] if in_l1 else None)
    return {
        "kernels": len(rows),
        "mape_l1_compute_pct": mape((r["predicted"], r["measured"]) for r in l1),
        "mape_all_pct": mape((r["predicted"], r["measured"]) for r in rows),
        "sim_mape_l1_compute_pct": mape((r["simulated"], r["measured"]) for r in l1 if r["simulated"]),
        "cyclone_mape_l1_compute_pct": mape((r["cyclone"], r["measured"]) for r in l1),
        "kendall_tau": kendall_tau([r["predicted"] for r in rows], [r["measured"] for r in rows]),
        "directional_correct": sum(p["agrees"] for p in compared.values()),
        "directional_pairs": len(compared),
        "pairs": compared,
        "l2_bandwidth": hint,
    }
