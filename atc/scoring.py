from typing import Dict


def _score_linear(value: float, min_v: float, max_v: float) -> float:
    if max_v <= min_v:
        return 0.0
    v = max(min(value, max_v), min_v)
    return float(100.0 * (v - min_v) / (max_v - min_v))


def score_traits(traits: Dict[str, float]) -> Dict[str, float]:
    """Convert measurements to standardized 0-100 scores and a composite.

    Assumptions:
    - If scale is unknown, larger pixel values still map proportionally.
    - Ranges are illustrative; should be calibrated with domain data.
    """
    body_length = float(traits.get("body_length_cm", 0.0))
    height_withers = float(traits.get("height_at_withers_cm", 0.0))
    chest_width = float(traits.get("chest_width_cm", 0.0))
    rump_angle_deg = float(traits.get("rump_angle_deg", 0.0))

    # Typical dairy ranges (rough illustrative defaults). Tune per breed.
    score_body_length = _score_linear(body_length, 80.0, 170.0)
    score_height_withers = _score_linear(height_withers, 95.0, 160.0)
    score_chest_width = _score_linear(chest_width, 25.0, 60.0)

    # Rump angle: target mild slope ~ -10 to +10 degrees
    # Convert to proximity score: 100 at 0 deg, 0 at 45+ deg
    ra = abs(rump_angle_deg)
    score_rump_angle = float(max(0.0, 100.0 * (1.0 - min(ra, 45.0) / 45.0)))

    # Composite weighting (tunable)
    w = {
        "body": 0.35,
        "height": 0.30,
        "chest": 0.20,
        "rump": 0.15,
    }
    composite = (
        score_body_length * w["body"]
        + score_height_withers * w["height"]
        + score_chest_width * w["chest"]
        + score_rump_angle * w["rump"]
    )

    return {
        "score_body_length": round(score_body_length, 2),
        "score_height_withers": round(score_height_withers, 2),
        "score_chest_width": round(score_chest_width, 2),
        "score_rump_angle": round(score_rump_angle, 2),
        "composite_score": round(float(composite), 2),
    }


