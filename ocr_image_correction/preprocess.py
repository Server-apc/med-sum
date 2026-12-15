import fitz
import cv2
import numpy as np
import os


# ─────────────────────────────────────────────────────────────────────────────
# ORIENTATION HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def _detect_skew_angle(gray: np.ndarray) -> float:
    """
    Robust skew detection for phone-captured scans.

    Key design decisions vs the naive Hough approach:
    ─────────────────────────────────────────────────
    1. LONG LINES ONLY  (> 25% of image width)
       Short lines come from table cell borders, logo edges, underlines.
       Short lines come from table cell borders, logo edges, underlines.
       Text baselines are long.  Filtering by length strongly prefers text.

    2. WEIGHTED MEDIAN by line length
       A 1500-px text baseline outweighs a 200-px table tick.

    3. CONSISTENCY GATE  (std-dev < 1.5°)
       If the accepted lines disagree by more than 1.5°, the image likely
       has perspective distortion (trapezoid warp from phone angle), not a
       simple rotation.  In that case we return 0 and skip correction — a
       wrong correction is worse than no correction.

    4. HARD ANGLE CAP  (0.3° … 4°)
       Phone scans rarely have pure rotation > 4°; beyond that it is
       perspective, not skew.  Sub-0.3° is sensor noise.

    Returns the skew angle in degrees, or 0.0 if correction is not safe.
    Convention: positive = text lines slope DOWN to the right (clockwise scan).
    """
    edges = cv2.Canny(gray, 50, 150, apertureSize=3)

    min_line_len = gray.shape[1] // 4      # must span ≥ 25% of width

    lines = cv2.HoughLinesP(
        edges,
        rho=1,
        theta=np.pi / 180,
        threshold=80,
        minLineLength=min_line_len,
        maxLineGap=15,
    )

    if lines is None:
        return 0.0

    angles  = []
    weights = []

    for line in lines:
        x1, y1, x2, y2 = line[0]
        dx = x2 - x1
        dy = y2 - y1
        if dx == 0:
            continue
        angle = np.degrees(np.arctan2(dy, dx))
        # Accept only near-horizontal lines (text baselines)
        if not (-8.0 < angle < 8.0):
            continue
        length = np.hypot(dx, dy)
        angles.append(angle)
        weights.append(length)

    if not angles:
        return 0.0

    angles  = np.array(angles,  dtype=np.float32)
    weights = np.array(weights, dtype=np.float32)

    # Weighted median
    sort_idx       = np.argsort(angles)
    angles_sorted  = angles[sort_idx]
    weights_sorted = weights[sort_idx]
    cumulative     = np.cumsum(weights_sorted)
    median_angle   = float(angles_sorted[np.searchsorted(cumulative, cumulative[-1] / 2)])

    # Consistency gate: std-dev of angles (unweighted, simpler) must be low
    std_dev = float(np.std(angles))
    if std_dev > 1.5:
        print(f"  [skew] Angle std-dev={std_dev:.2f}° too high → likely perspective warp, skipping")
        return 0.0

    # Hard cap
    if abs(median_angle) < 0.3 or abs(median_angle) > 4.0:
        return 0.0

    return median_angle


def _deskew(img: np.ndarray, angle: float) -> np.ndarray:
    """
    Rotate image by -angle degrees about its centre (counter-clockwise for
    positive angle, which corrects a clockwise-tilted scan).
    Works on both grayscale and BGR images.
    Uses BORDER_REPLICATE so no black edges are introduced.
    """
    h, w = img.shape[:2]
    centre = (w / 2.0, h / 2.0)
    M = cv2.getRotationMatrix2D(centre, -angle, 1.0)
    return cv2.warpAffine(
        img, M, (w, h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )


def _is_upside_down(gray_raw: np.ndarray) -> bool:
    """
    3-signal majority-vote detector for 180° rotated pages.
    Accepts the RAW (pre-binarisation) grayscale image for best results.

    Signal 1 – Largest solid dark block location
        Medical letterheads have a large filled logo/header bar.
        On a correct page it is near the top; if it is in the bottom 60%
        the page is upside-down.
        Kernel size is computed adaptively from image dimensions so it
        works across different scan DPIs (was fixed-size before → always
        abstained on high-res images).

    Signal 2 – Text-row centre-of-mass asymmetry
        Measures where within the top-third and bottom-third the ink mass
        sits.  Correct pages: top-band centroid < 0.5 (ascenders pull up).
        Upside-down: top-band centroid > 0.55.

    Signal 3 – Vertical Sobel polarity on RAW image
        Positive Sobel-Y = dark pixel ABOVE light pixel = top of a stroke.
        This is the dominant direction for correctly oriented characters.
        Running on the raw gray (not the binarised output) gives the
        full gradient dynamic range — binarised images always return ~0.50
        because OTSU makes gradients symmetric.

    Majority vote: ≥ 2 of 3 signals must agree on "flipped".
    """
    h, w = gray_raw.shape

    # Shared binarisation (text = white on black)
    _, bw = cv2.threshold(gray_raw, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    votes_flipped = 0

    # ── Signal 1: adaptive solid-block detector ───────────────────────────
    _, dark_mask = cv2.threshold(gray_raw, 60, 255, cv2.THRESH_BINARY_INV)

    # Kernel size = ~2% of image height × ~5% of image width
    # This scales correctly from 300-DPI (3000×4000) down to 96-DPI scans
    kh = max(5, h // 50)
    kw = max(5, w // 20)
    block_kernel = np.ones((kh, kw), np.uint8)
    solid_blocks = cv2.erode(dark_mask, block_kernel, iterations=2)

    contours, _ = cv2.findContours(
        solid_blocks, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    if contours:
        largest    = max(contours, key=cv2.contourArea)
        area       = cv2.contourArea(largest)
        min_area   = (h * w) * 0.001          # must be > 0.1% of image
        if area > min_area:
            _, y_blk, _, blk_h = cv2.boundingRect(largest)
            centre_y = (y_blk + blk_h / 2.0) / h
            if centre_y > 0.60:
                votes_flipped += 1
                print(f"  [orientation] Signal 1 (block at {centre_y:.2f}) → flipped")
            else:
                print(f"  [orientation] Signal 1 (block at {centre_y:.2f}) → correct")
        else:
            print(f"  [orientation] Signal 1 (largest block too small: {area:.0f}px) → abstain")
    else:
        print("  [orientation] Signal 1 (no solid block found) → abstain")

    # ── Signal 2: centre-of-mass asymmetry ───────────────────────────────
    row_ink = np.sum(bw > 0, axis=1).astype(np.float32)

    def _centroid_ratio(band: np.ndarray) -> float:
        total = float(np.sum(band))
        if total < 1:
            return 0.5
        idx = np.arange(len(band), dtype=np.float32)
        return float(np.dot(idx, band) / total) / len(band)

    top_c = _centroid_ratio(row_ink[: h // 3])
    bot_c = _centroid_ratio(row_ink[2 * h // 3 :])

    if top_c > 0.55 and bot_c < 0.45:
        votes_flipped += 1
        print(f"  [orientation] Signal 2 (top={top_c:.2f} bot={bot_c:.2f}) → flipped")
    else:
        print(f"  [orientation] Signal 2 (top={top_c:.2f} bot={bot_c:.2f}) → correct")

    # ── Signal 3: Sobel polarity on RAW grayscale ─────────────────────────
    # CRITICAL: must run on gray_raw (not binarised), otherwise binarised
    # images always return pos_ratio ≈ 0.500 (symmetric gradients).
    sobel_y = cv2.Sobel(gray_raw, cv2.CV_32F, 0, 1, ksize=3)

    pos_sum = float(np.sum(sobel_y[sobel_y > 0]))
    neg_sum = float(np.abs(np.sum(sobel_y[sobel_y < 0])))
    total   = pos_sum + neg_sum

    if total > 0:
        pos_ratio = pos_sum / total
        # pos_ratio > 0.5 → dark-on-top dominant → correct orientation
        # < 0.48 → light-on-top dominant → upside-down
        if pos_ratio < 0.48:
            votes_flipped += 1
            print(f"  [orientation] Signal 3 (pos_ratio={pos_ratio:.3f}) → flipped")
        else:
            print(f"  [orientation] Signal 3 (pos_ratio={pos_ratio:.3f}) → correct")
    else:
        print("  [orientation] Signal 3 (zero gradient) → abstain")

    print(f"  [orientation] Vote: {votes_flipped}/3 → {'FLIP 180°' if votes_flipped >= 2 else 'keep as-is'}")
    return votes_flipped >= 2


def correct_orientation(img_bgr: np.ndarray) -> np.ndarray:
    """
    Full orientation pipeline:
      1. 180° flip detection & correction  (runs on raw BGR)
      2. Small-angle deskew                (runs after flip, on raw BGR)

    Both steps operate on the RAW image before any binarisation/threshold
    so that gradient-based signals have full dynamic range.

    Returns the corrected BGR image ready for the binarisation pipeline.
    """
    # Keep a raw gray reference throughout for orientation signals
    gray_raw = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

    # ── Step 1: 180° flip ────────────────────────────────────────────────
    if _is_upside_down(gray_raw):
        print("  [orientation] → Rotating 180°")
        img_bgr  = cv2.rotate(img_bgr, cv2.ROTATE_180)
        gray_raw = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

    # ── Step 2: skew correction ──────────────────────────────────────────
    skew = _detect_skew_angle(gray_raw)
    if abs(skew) >= 0.3:
        print(f"  [orientation] → Deskewing by {-skew:.2f}°")
        img_bgr = _deskew(img_bgr, skew)

    return img_bgr


# ─────────────────────────────────────────────────────────────────────────────
# ADAPTIVE IMAGE ENHANCEMENT
# ─────────────────────────────────────────────────────────────────────────────

def _estimate_scan_quality(gray: np.ndarray) -> dict:
    """
    Estimate scan characteristics to drive adaptive parameter selection.

    Returns a dict with:
      - 'contrast'  : float 0-1  (low = washed-out phone scan)
      - 'noise'     : float 0-1  (high = noisy background)
      - 'dark_bg'   : bool       (True = dark background, light text)
      - 'resolution': str        ('low' | 'medium' | 'high')
    """
    h, w = gray.shape

    # Contrast: normalised range of the middle 98th percentile
    p1, p99 = np.percentile(gray, [1, 99])
    contrast = float(p99 - p1) / 255.0

    # Noise: std-dev of a smoothed-then-subtracted image
    blurred    = cv2.GaussianBlur(gray, (5, 5), 0)
    noise_img  = cv2.absdiff(gray, blurred)
    noise      = float(np.mean(noise_img)) / 255.0

    # Background tone: median pixel value
    dark_bg = float(np.median(gray)) < 128

    # Resolution bucket
    pixels = h * w
    if pixels < 1_000_000:
        resolution = 'low'
    elif pixels < 5_000_000:
        resolution = 'medium'
    else:
        resolution = 'high'

    return {
        'contrast':   contrast,
        'noise':      noise,
        'dark_bg':    dark_bg,
        'resolution': resolution,
    }


def _enhance(gray: np.ndarray, quality: dict) -> np.ndarray:
    """
    Adaptive enhancement pipeline.  Parameters scale with scan quality
    so the same code works on a crisp flatbed scan, a dim phone capture,
    or a high-contrast photocopy.
    """
    # ── Invert dark-background images so text is always dark-on-white ────
    if quality['dark_bg']:
        gray = cv2.bitwise_not(gray)

    # ── Denoise: strength scales with noise level ─────────────────────────
    if quality['noise'] > 0.04:
        h_strength = int(np.clip(quality['noise'] * 120, 5, 20))
        gray = cv2.fastNlMeansDenoising(
            gray, None,
            h=h_strength,
            templateWindowSize=7,
            searchWindowSize=21,
        )
    elif quality['noise'] > 0.015:
        gray = cv2.GaussianBlur(gray, (3, 3), 0)
    # else: clean enough, skip denoising

    # ── CLAHE: clip and tile size scale with contrast ─────────────────────
    if quality['contrast'] < 0.4:
        # Low contrast (phone in poor light) → stronger CLAHE
        clip  = 4.0
        tiles = (8, 8)
    elif quality['contrast'] < 0.65:
        clip  = 2.0
        tiles = (16, 16)
    else:
        # Already high contrast → gentle CLAHE to avoid over-sharpening
        clip  = 1.0
        tiles = (32, 32)

    clahe = cv2.createCLAHE(clipLimit=clip, tileGridSize=tiles)
    gray  = clahe.apply(gray)

    # ── Binarisation ──────────────────────────────────────────────────────
    # For very low-contrast images OTSU alone struggles; combine with
    # adaptive threshold and take the logical AND (intersection of text).
    if quality['contrast'] < 0.35:
        blurred       = cv2.GaussianBlur(gray, (5, 5), 0)
        _, otsu       = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        block_size    = max(11, (min(gray.shape) // 40) | 1)   # must be odd
        adaptive      = cv2.adaptiveThreshold(
            blurred, 255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            block_size, 10,
        )
        binary = cv2.bitwise_and(otsu, adaptive)
    else:
        blurred = cv2.GaussianBlur(gray, (3, 3), 0)
        _, binary = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # ── Morphological cleanup ─────────────────────────────────────────────
    # Kernel size: 1px for high-res, 2px for low-res (avoids merging chars)
    k = 1 if quality['resolution'] == 'high' else 2
    kernel  = np.ones((k, k), np.uint8)
    cleaned = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)

    # ── Sharpening ────────────────────────────────────────────────────────
    sharpen_kernel = np.array(
        [[0, -1, 0], [-1, 5, -1], [0, -1, 0]], dtype=np.float32
    )
    sharpened = cv2.filter2D(cleaned, -1, sharpen_kernel)
    _, final  = cv2.threshold(sharpened, 127, 255, cv2.THRESH_BINARY)

    return final


# ─────────────────────────────────────────────────────────────────────────────
# MAIN PREPROCESSING PIPELINE
# ─────────────────────────────────────────────────────────────────────────────

def preprocess_pdf_for_ocr(pdf_path: str, output_dir: str) -> list[str]:
    """
    Full preprocessing pipeline for phone-scanned medical PDFs.

    Steps per page:
      1. Extract embedded image from PDF
      2. Correct orientation (180° flip + small-angle deskew)  ← on raw image
      3. Crop page margins (5% each side)
      4. Estimate scan quality
      5. Adaptive enhancement (denoise → CLAHE → binarise → morph → sharpen)
      6. Save OCR-ready PNG

    Adaptive parameters mean the same pipeline handles:
      • High-res flatbed scans (low noise, high contrast)
      • Phone captures in good light (medium noise, medium contrast)
      • Phone captures in poor light (high noise, low contrast)
      • Dark-background / inverted pages
    """
    os.makedirs(output_dir, exist_ok=True)
    processed_image_paths = []

    doc = fitz.open(pdf_path)

    for page_num, page in enumerate(doc):
        print(f"\nProcessing page {page_num + 1}...")

        # ── 1. Extract embedded image ─────────────────────────────────────
        page_images = page.get_images(full=True)
        if not page_images:
            print(f"  No embedded image on page {page_num + 1}, skipping.")
            continue

        xref = page_images[0][0]
        raw  = doc.extract_image(xref)
        buf  = np.frombuffer(raw["image"], dtype=np.uint8)
        img  = cv2.imdecode(buf, cv2.IMREAD_COLOR)

        if img is None:
            print(f"  Failed to decode image on page {page_num + 1}, skipping.")
            continue

        # ── 2. Orientation correction (on raw BGR, before any processing) ─
        img = correct_orientation(img)

        # ── 3. Crop margins ───────────────────────────────────────────────
        h, w   = img.shape[:2]
        top    = int(h * 0.05)
        bottom = int(h * 0.93)
        left   = int(w * 0.04)
        right  = int(w * 0.96)
        img    = img[top:bottom, left:right]

        # ── 4. Estimate scan quality ──────────────────────────────────────
        gray    = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        quality = _estimate_scan_quality(gray)
        print(f"  [quality] contrast={quality['contrast']:.2f}  "
              f"noise={quality['noise']:.3f}  "
              f"dark_bg={quality['dark_bg']}  "
              f"res={quality['resolution']}")

        # ── 5. Adaptive enhancement ───────────────────────────────────────
        final = _enhance(gray, quality)

        # ── 6. Save ───────────────────────────────────────────────────────
        image_path = os.path.join(output_dir, f"ocr_ready_page_{page_num + 1}.png")
        cv2.imwrite(image_path, final, [cv2.IMWRITE_PNG_COMPRESSION, 1])
        processed_image_paths.append(image_path)
        print(f"  Saved: {image_path}")

    return processed_image_paths