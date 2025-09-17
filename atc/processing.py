from typing import Dict, Any, Optional, Tuple

import cv2
import numpy as np


def _largest_contour(binary: np.ndarray) -> Optional[np.ndarray]:
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    contours = sorted(contours, key=cv2.contourArea, reverse=True)
    return contours[0]


def _segment_animal(image_bgr: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    # Adaptive threshold to accommodate varied lighting
    thr = cv2.adaptiveThreshold(
        blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 35, 5
    )
    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(thr, cv2.MORPH_CLOSE, kernel, iterations=2)
    cnt = _largest_contour(mask)
    if cnt is None:
        return mask, np.zeros_like(mask)
    full_mask = np.zeros_like(mask)
    cv2.drawContours(full_mask, [cnt], -1, 255, thickness=cv2.FILLED)
    return full_mask, cnt


def _compute_measurements(image_bgr: np.ndarray, contour: np.ndarray) -> Tuple[Dict[str, float], np.ndarray]:
    h, w = image_bgr.shape[:2]
    viz = image_bgr.copy()
    cv2.drawContours(viz, [contour], -1, (0, 255, 0), 2)

    x, y, bw, bh = cv2.boundingRect(contour)
    cv2.rectangle(viz, (x, y), (x + bw, y + bh), (255, 0, 0), 2)

    rect = cv2.minAreaRect(contour)
    (cx, cy), (rw, rh), angle = rect
    box = cv2.boxPoints(rect)
    box = box.astype(np.intp)
    cv2.drawContours(viz, [box], 0, (0, 0, 255), 2)

    # Fit ellipse for major/minor axis (requires >=5 points)
    body_length_px = float(max(rw, rh))
    if len(contour) >= 5:
        ellipse = cv2.fitEllipse(contour)
        (ex, ey), (major, minor), eangle = ellipse
        body_length_px = float(max(major, minor))
        cv2.ellipse(viz, ellipse, (255, 255, 0), 2)
    
    height_at_withers_px = float(bh)

    # Chest width approximation: width at 40% of bbox height from top
    sample_y = int(y + 0.4 * bh)
    sample_y = max(0, min(h - 1, sample_y))
    row = np.where(contour[:, 0, 1] == sample_y)[0]
    if row.size == 0:
        # fallback: scanline across mask
        mask = np.zeros((h, w), dtype=np.uint8)
        cv2.drawContours(mask, [contour], -1, 255, thickness=cv2.FILLED)
        scan = mask[sample_y, :]
        xs = np.where(scan > 0)[0]
        chest_width_px = float(xs.max() - xs.min()) if xs.size > 0 else float(min(bw, bh) * 0.35)
    else:
        pts = contour[row][:, 0, :]
        chest_width_px = float(pts[:, 0].max() - pts[:, 0].min())
    cv2.line(viz, (x, sample_y), (x + bw, sample_y), (255, 200, 0), 2)

    # Rump angle approximation using PCA on hind third points
    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.drawContours(mask, [contour], -1, 255, thickness=cv2.FILLED)
    hind_x0 = int(x + 0.66 * bw)
    hind_roi = mask[y : y + bh, hind_x0 : x + bw]
    ys, xs = np.where(hind_roi > 0)
    rump_angle_deg = 0.0
    if xs.size >= 2:
        pts = np.vstack([xs.astype(np.float32), ys.astype(np.float32)]).T
        pts -= pts.mean(axis=0, keepdims=True)
        cov = np.cov(pts.T)
        eigvals, eigvecs = np.linalg.eig(cov)
        idx = np.argmax(eigvals)
        vec = eigvecs[:, idx]
        rump_angle_deg = float(np.degrees(np.arctan2(vec[1], vec[0])))
    
    traits = {
        "scale_cm_per_px": 0.0,  # will be updated by caller
        "body_length_px": float(body_length_px),
        "height_at_withers_px": float(height_at_withers_px),
        "chest_width_px": float(chest_width_px),
        "rump_angle_deg": float(rump_angle_deg),
    }

    return traits, viz


def extract_traits_from_image(
    image_rgb: np.ndarray,
    reference_height_cm: Optional[float] = None,
    mode: str = "auto",
) -> Tuple[Dict[str, float], Dict[str, Any]]:
    """Extract basic conformation traits from an RGB image.

    Returns traits in pixels and converted to cm when scale known, and a debug dict with visualization.
    """
    image_bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
    mask, contour = _segment_animal(image_bgr)
    traits_px: Dict[str, float] = {
        "scale_cm_per_px": 0.0,
        "body_length_px": 0.0,
        "height_at_withers_px": 0.0,
        "chest_width_px": 0.0,
        "rump_angle_deg": 0.0,
    }
    viz = None
    if isinstance(contour, np.ndarray) and contour.size > 0:
        traits_px, viz = _compute_measurements(image_bgr, contour)
    else:
        viz = image_bgr

    # Scaling to cm if a reference height is provided
    scale_cm_per_px = 0.0
    if reference_height_cm and traits_px["height_at_withers_px"] > 0:
        scale_cm_per_px = float(reference_height_cm / traits_px["height_at_withers_px"])
    traits_px["scale_cm_per_px"] = scale_cm_per_px

    def to_cm(px: float) -> float:
        return float(px * scale_cm_per_px) if scale_cm_per_px > 0 else float(px)

    traits_cm = {
        "scale_cm_per_px": scale_cm_per_px,
        "body_length_cm": to_cm(traits_px["body_length_px"]),
        "height_at_withers_cm": to_cm(traits_px["height_at_withers_px"]),
        "chest_width_cm": to_cm(traits_px["chest_width_px"]),
        "rump_angle_deg": traits_px["rump_angle_deg"],
    }

    debug: Dict[str, Any] = {
        "mask": mask,
        "viz": viz[:, :, ::-1] if viz is not None else None,  # back to RGB for Streamlit
        "mode": mode,
    }
    return traits_cm, debug


