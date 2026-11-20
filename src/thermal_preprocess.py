"""Preprocessing termico unificato offline -> WhiteHot 1-canale (mode='L', 0=freddo -> 255=caldo).

Gestisce in modo deterministico e completamente unsupervised (senza usare label):
1. FLAME2: distingue per-frame palette Rainbow (frame >= ~17380) da Ironbow (NoFire + primi Fire).
2. FireMan-UAV-RGBT: recupera i pixel Red/Orange/Yellow-Tint (isoterma DJI su sfondo grigio)
   che .convert('L') scurirebbe a grigio ~76, e rimuove il testo bianco OSD DJI fisso in alto a sx.
3. RGBT-3M: inverte (255 - img) i segmenti Black-Hot preservando i bordi neri di warping,
   rimuove l'OSD DJI fisso (video1, video10) e applica hole-filling morfologico stretto
   per riparare i crateri scuri (Dark-Core) racchiusi da anelli caldi saturi.
"""

import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from matplotlib.colors import rgb_to_hsv
from PIL import Image
from scipy import ndimage


RGBT3M_OSD_VIDEOS = {"video1", "video10"}
FIREMAN_OSD_VIDEOS = {
    "dji_video_002",
    "dji_video_003",
    "dji_video_005",
    "dji_video_006",
    "dji_video_007",
    "dji_video_008",
    "dji_video_009",
}
FIREMAN_MC_OSD_VIDEOS = {
    "train/video_t_01",
    "train/video_t_02",
    "train/video_t_03",
    "val/video_t_01",
    "test/video_t_01",
}


def _mask_osd_box(gray_f32, x1, y1, x2, y2, text_delta=20.0, ignore_zero_border=False):
    """Rimuove selettivamente le lettere bianche OSD dentro [y1:y2, x1:x2] sostituendole col fondo locale."""
    h, w = gray_f32.shape
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, x2), min(h, y2)
    if x2 <= x1 or y2 <= y1:
        return gray_f32

    roi = gray_f32[y1:y2, x1:x2]
    # Striscia immediatamente sotto il box OSD per stimare il fondo locale (cielo o terreno)
    by1, by2 = min(h, y2 + 2), min(h, y2 + 18)
    strip = gray_f32[by1:by2, x1:x2]
    if ignore_zero_border:
        valid_strip = strip[strip > 2.0]
        local_bg = float(np.median(valid_strip)) if valid_strip.size >= 20 else float(np.median(strip))
    else:
        local_bg = float(np.median(strip))

    # Identifica i pixel di testo chiaramente piu' luminosi del fondo locale (anche su cielo nero)
    text_thr = max(min(145.0, local_bg + 55.0), local_bg + text_delta)
    text_mask = roi > text_thr
    if text_mask.sum() < 20:
        return gray_f32

    text_mask = ndimage.binary_dilation(text_mask, structure=np.ones((5, 5)))
    out = gray_f32.copy()
    out_roi = out[y1:y2, x1:x2]
    out_roi[text_mask] = local_bg
    return out


# =====================================================================
# 1. FLAME2 (Ironbow vs Rainbow)
# =====================================================================
def is_flame2_rainbow(rgb_uint8):
    """Distingue i frame FLAME2 in palette Rainbow (sfondo rosso-scuro / verde-ciano) da Ironbow."""
    arr = rgb_uint8.astype(np.float32)
    has_green_cyan = ((arr[..., 1] > arr[..., 0] + 15.0) & (arr[..., 1] > 80.0)).mean() > 0.001
    has_dark_red_bg = (
        (arr[..., 0] > 70.0)
        & (arr[..., 0] < 170.0)
        & (arr[..., 1] < 25.0)
        & (arr[..., 2] < 25.0)
    ).mean() > 0.15
    return bool(has_green_cyan or has_dark_red_bg)


def rainbow_thermal_to_whitehot_uint8(rgb_uint8):
    """Converte la colormap Rainbow di FLAME2 in scala WhiteHot lineare [0, 255]."""
    arr = rgb_uint8.astype(np.float32) / 255.0
    hsv = rgb_to_hsv(arr)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]

    # Rosso scuro freddo vicino a h=0.0 con G basso -> srotolato oltre 1.0 (lato freddo).
    # I nuclei caldi arancio/giallo (h < 0.045 con G >= 0.18) restano sul lato caldo.
    is_cold_red = (h < 0.045) & (arr[..., 1] < 0.18)
    h_unwrapped = np.where(is_cold_red, h + 1.0, h)

    t = np.clip((1.02 - h_unwrapped) / 0.975, 0.0, 1.0)
    t = np.where((v > 0.85) & (s < 0.30), 1.0, t * np.clip(v / 0.50, 0.0, 1.0))
    return (np.clip(t, 0.0, 1.0) * 255.0).round().astype(np.uint8)


def convert_flame2_thermal_to_whitehot(rgb_uint8):
    """Converte un frame termico FLAME2: Rainbow -> HSV unwrap, Ironbow -> luminanza L."""
    if is_flame2_rainbow(rgb_uint8):
        return rainbow_thermal_to_whitehot_uint8(rgb_uint8)
    rgb = rgb_uint8.astype(np.float32)
    lum = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
    return np.clip(lum, 0.0, 255.0).round().astype(np.uint8)


# =====================================================================
# 2. FireMan-UAV-RGBT (Red-Tint recovery + DJI OSD removal)
# =====================================================================
def convert_fireman_thermal_to_whitehot(rgb_uint8, mask_osd=True):
    """Converte un frame termico FireMan in WhiteHot pulito.

    - Su frame Ironbow (colorati ovunque): luminanza L (gia' monotona).
    - Su frame Grayscale + Red-Tint DJI (isoterma rossa/arancio/gialla su fondo grigio):
      recupera i pixel caldi saturi (S > 0.40, hue caldo) mappandoli monotonicamente in [195, 255]
      in modo che il rosso puro non collassi a grigio ~76.
    - Sui video 640x512 con OSD bianco fisso DJI: rimuove il testo in [18:76, 24:248].
    """
    rgb = rgb_uint8.astype(np.float32)
    lum = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]

    ch_span = rgb.max(axis=-1) - rgb.min(axis=-1)
    gray_frac = float((ch_span < 12.0).mean())

    if gray_frac > 0.65:
        hsv = rgb_to_hsv(rgb / 255.0)
        h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
        warm_hue = (h < 0.18) | (h > 0.92)
        tint_mask = (
            warm_hue
            & (s > 0.40)
            & (v > 0.35)
            & (rgb[..., 0] > 110.0)
            & ((rgb[..., 0] - rgb[..., 2]) > 35.0)
        )
        if tint_mask.any():
            # Scala monotona: rosso scuro -> rosso vivo -> arancio -> giallo -> bianco
            hot_val = 195.0 + 60.0 * np.clip(
                (0.6 * rgb[..., 0] + 0.4 * rgb[..., 1]) / 255.0, 0.0, 1.0
            )
            lum = np.where(tint_mask, np.maximum(lum, hot_val), lum)

    if mask_osd and lum.shape == (512, 640):
        lum = _mask_osd_box(
            lum, x1=24, y1=18, x2=248, y2=76, text_delta=20.0, ignore_zero_border=False
        )

    return np.clip(lum, 0.0, 255.0).round().astype(np.uint8)


# =====================================================================
# 3. RGBT-3M (Black-Hot inversion + OSD removal + Dark-Core hole-fill)
# =====================================================================
def is_rgbt3m_blackhot(gray_f32):
    """Rileva frame Black-Hot in RGBT-3M in modo 100% unsupervised dall'istogramma dei pixel validi."""
    valid = gray_f32[gray_f32 > 2.0]
    if valid.size < 100:
        return False
    p50, p75, p95 = np.percentile(valid, [50.0, 75.0, 95.0])
    return bool((p50 > 95.0) and (p75 > 145.0) and (p95 > 185.0))


def fill_thermal_dark_cores(gray_f32):
    """Ripara i crateri scuri (Dark-Core) racchiusi da anelli caldi saturi (>= 185).

    Criteri stretti per evitare falsi riempimenti su terreno/nuvole nei frame smoke-only:
    - Anello caldo ad alta intensita' (>= max(185, min(215, p50 + 75)))
    - Chiusura morfologica leggera 3x3
    - Area compatta del cratere: 2 <= area <= 1800 px
    - Almeno il 75% del bordo adiacente deve appartenere all'anello caldo
    - Contrasto reale: il nucleo deve essere almeno 20 livelli piu' scuro del bordo
    """
    valid = gray_f32[gray_f32 > 2.0]
    if valid.size < 100:
        return gray_f32

    p50 = float(np.median(valid))
    ring_thr = max(185.0, min(215.0, p50 + 75.0))
    hot_ring = gray_f32 >= ring_thr
    if int(hot_ring.sum()) < 15:
        return gray_f32

    hot_sealed = ndimage.binary_closing(hot_ring, structure=np.ones((3, 3)))
    filled = ndimage.binary_fill_holes(hot_sealed)
    holes = filled & (~hot_ring)
    if not holes.any():
        return gray_f32

    labeled, n_comp = ndimage.label(holes)
    out = gray_f32.copy()
    sizes = ndimage.sum(holes, labeled, range(1, n_comp + 1))

    for cid, sz in enumerate(sizes, start=1):
        if sz < 2 or sz > 1800:
            continue
        comp = labeled == cid
        dil = ndimage.binary_dilation(comp, structure=np.ones((3, 3))) & (~comp)
        bvals = gray_f32[dil]
        if bvals.size == 0:
            continue
        if (bvals >= ring_thr - 15.0).mean() >= 0.75:
            fill_val = float(np.percentile(bvals, 90.0))
            comp_p50 = float(np.median(gray_f32[comp]))
            if (fill_val - comp_p50) >= 20.0:
                mask_raise = comp & (out < fill_val)
                out[mask_raise] = fill_val

    return out


def convert_rgbt3m_thermal_to_whitehot(gray_u8, mask_osd=True, fill_dark_cores=True):
    """Normalizza un frame termico RGBT-3M in WhiteHot coerente."""
    orig = gray_u8.astype(np.float32)
    warp_border = orig <= 2.0

    if is_rgbt3m_blackhot(orig):
        arr = 255.0 - orig
        arr[warp_border] = 0.0
    else:
        arr = orig.copy()

    # OSD DJI fisso in RGBT-3M (solo video1 e video10): (23, 2, 265, 54) -> padding (18, 0, 272, 60)
    if mask_osd and arr.shape == (480, 640):
        arr = _mask_osd_box(
            arr, x1=18, y1=0, x2=272, y2=60, text_delta=20.0, ignore_zero_border=True
        )

    if fill_dark_cores:
        arr = fill_thermal_dark_cores(arr)
        arr[warp_border] = 0.0

    return np.clip(arr, 0.0, 255.0).round().astype(np.uint8)


# =====================================================================
# Offline cache helpers (single & parallel)
# =====================================================================
def _process_one_task(task):
    kind, src_path, dst_path, force = task
    if (not force) and os.path.isfile(dst_path):
        return False
    os.makedirs(os.path.dirname(dst_path), exist_ok=True)
    if kind == "flame2":
        rgb = np.array(Image.open(src_path).convert("RGB"))
        wh = convert_flame2_thermal_to_whitehot(rgb)
    elif kind == "fireman":
        rgb = np.array(Image.open(src_path).convert("RGB"))
        vid_id = os.path.basename(os.path.dirname(os.path.dirname(src_path)))
        wh = convert_fireman_thermal_to_whitehot(
            rgb, mask_osd=(vid_id in FIREMAN_OSD_VIDEOS)
        )
    elif kind == "fireman_mc":
        rgb = np.array(Image.open(src_path).convert("RGB"))
        vid_dir = os.path.dirname(os.path.dirname(src_path))
        vid_id = os.path.basename(vid_dir)
        split_name = os.path.basename(os.path.dirname(vid_dir))
        wh = convert_fireman_thermal_to_whitehot(
            rgb, mask_osd=(f"{split_name}/{vid_id}" in FIREMAN_MC_OSD_VIDEOS)
        )
    elif kind == "rgbt3m":
        gray = np.array(Image.open(src_path).convert("L"))
        vid_id = os.path.basename(src_path).split("_")[0]
        wh = convert_rgbt3m_thermal_to_whitehot(
            gray, mask_osd=(vid_id in RGBT3M_OSD_VIDEOS), fill_dark_cores=True
        )
    else:
        raise ValueError(f"Tipo preprocessing termico sconosciuto: {kind}")

    Image.fromarray(wh, mode="L").save(dst_path, quality=95)
    return True


def ensure_thermal_cache_batch(tasks, force=False, max_workers=8):
    """Genera in parallelo le immagini termiche WhiteHot mancanti (o tutte se force=True)."""
    pending = [
        (kind, src, dst, force)
        for kind, src, dst in tasks
        if force or not os.path.isfile(dst)
    ]
    if not pending:
        return 0
    if len(pending) < 32 or max_workers <= 1:
        return sum(1 for t in pending if _process_one_task(t))
    with ProcessPoolExecutor(max_workers=max_workers) as ex:
        return sum(1 for done in ex.map(_process_one_task, pending, chunksize=32) if done)
