#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Aug 12 16:55:20 2025

@author: hrashi4
"""

import os
import numpy as np
import pandas as pd
from PIL import Image
from typing import Tuple, List

import os
import numpy as np
import pandas as pd
from PIL import Image
from typing import Tuple, List, Optional

def _compute_stats(img: Image.Image) -> Tuple[float, float, float]:
    if img.mode != "RGB":
        img = img.convert("RGB")

    # Resize for speed (keep aspect ratio; min side ≈512)
    w, h = img.size
    min_side_target = 512
    scale = min_side_target / min(w, h) if min(w, h) > min_side_target else 1.0
    if scale < 1.0:
        img = img.resize((int(w * scale), int(h * scale)), Image.BILINEAR)

    arr = np.asarray(img, dtype=np.uint8)
    R = arr[..., 0].astype(np.float32)
    G = arr[..., 1].astype(np.float32)
    B = arr[..., 2].astype(np.float32)
    gray = (R + G + B) / 3.0

    # 1) black border fraction
    black_mask = (arr <= 5).all(axis=-1)
    black_frac = float(black_mask.mean())

    # 2) center vs edge brightness
    H, W = gray.shape
    cy, cx = H / 2.0, W / 2.0
    Y, X = np.ogrid[:H, :W]
    dist = np.sqrt((Y - cy) ** 2 + (X - cx) ** 2)
    r_min = 0.3 * min(H, W) / 2.0
    r_edge = 0.8 * min(H, W) / 2.0
    center_mask = dist <= r_min
    edge_mask = dist >= r_edge
    if center_mask.sum() == 0:
        center_mask = np.ones_like(gray, dtype=bool)
    if edge_mask.sum() == 0:
        edge_mask = np.ones_like(gray, dtype=bool)
    center_minus_edge = float(gray[center_mask].mean() - gray[edge_mask].mean())

    # 3) green dominance
    rb_mean = ((R + B) / 2.0).mean()
    g_mean = G.mean()
    green_ratio = float(g_mean / max(1.0, rb_mean))

    return black_frac, center_minus_edge, green_ratio


def screen_fundus_from_list(
    folder_path: str,
    csv_with_filenames: str,
    output_csv: str,
    saveDir: str,
    black_frac_thresh: float = 0.50,   # HIGH threshold: strong black borders = possible Aptos-style
    center_edge_thresh: float = 10.0,
    green_ratio_thresh: float = 1.6,
    min_triggers_for_exclude: int = 2
) -> pd.DataFrame:
    """
    Only process images whose filenames are listed in a CSV.

    CSV must contain either a column 'de_FileName' (preferred) or filenames in the first column.
    'label' column is optional; if missing or NaN, label is set to None in outputs.

    Heuristics for exclusion:
        1. Black fraction (black_frac): % of pixels that are nearly black (RGB ≤ 5).
           High values usually indicate a circular cropped fundus with black background.
           This is a major determining factor for detecting Aptos-style preprocessing.
        2. Center–edge brightness difference (center_minus_edge): large differences may indicate strong vignetting.
        3. Green channel dominance (green_ratio): high ratio indicates aggressive vessel contrast enhancement.

    Exclusion decision: if at least `min_triggers_for_exclude` of these exceed thresholds.
    """
    os.makedirs(saveDir, exist_ok=True)

    df_names = pd.read_csv(csv_with_filenames)
    df_names = df_names[df_names['label']==1]; df_names = df_names.reset_index()

    # Pick filename column
    fname_col = 'de_FileName' if 'de_FileName' in df_names.columns else df_names.columns[0]
    filenames = df_names[fname_col].astype(str).tolist()

    # Build a fast filename -> label map (label optional)
    label_map = None
    if 'label' in df_names.columns:
        tmp = df_names[[fname_col, 'label']].drop_duplicates(subset=[fname_col])
        label_map = dict(zip(tmp[fname_col].astype(str), tmp['label']))

    def _get_label(fn: str) -> Optional[int]:
        if label_map is None:
            return None
        val = label_map.get(fn, None)
        try:
            if pd.isna(val):
                return None
            return int(val)
        except Exception:
            return None

    rows: List[Tuple[str, str, Optional[int]]] = []
    feature_rows: List[dict] = []

    total = len(filenames)
    for i, fn in enumerate(filenames, 1):
        path = os.path.join(folder_path, fn)
        label_val = _get_label(fn)

        if not os.path.isfile(path):
            rows.append((path, "exclude", label_val))
            feature_rows.append({
                "image_path": path,
                "black_frac": np.nan,
                "center_minus_edge": np.nan,
                "green_ratio": np.nan,
                "triggers": -1,
                "keep_exclude": "exclude",
                "label": label_val,
                "error": "File not found"
            })
            print(f"{i}/{total}: MISSING -> {fn}")
            continue

        try:
            with Image.open(path) as im:
                black_frac, center_minus_edge, green_ratio = _compute_stats(im)

            # Count how many heuristics exceed thresholds
            triggers = int(
                (black_frac >= black_frac_thresh) +     # High black fraction = likely Aptos-style
                (center_minus_edge >= center_edge_thresh) +
                (green_ratio >= green_ratio_thresh)
            )

            keep_exclude = "exclude" if triggers >= min_triggers_for_exclude else "keep"

            rows.append((path, keep_exclude, label_val))
            feature_rows.append({
                "image_path": path,
                "black_frac": black_frac,
                "center_minus_edge": center_minus_edge,
                "green_ratio": green_ratio,
                "triggers": triggers,
                "keep_exclude": keep_exclude,
                "label": label_val
            })
            print(f"{i}/{total}: {fn} -> {keep_exclude} (triggers={triggers})")

        except Exception as e:
            rows.append((path, "exclude", label_val))
            feature_rows.append({
                "image_path": path,
                "black_frac": np.nan,
                "center_minus_edge": np.nan,
                "green_ratio": np.nan,
                "triggers": -1,
                "keep_exclude": "exclude",
                "label": label_val,
                "error": str(e)
            })
            print(f"{i}/{total}: ERROR -> {fn} ({e})")

    df_out = pd.DataFrame(rows, columns=["image_path", "keep_exclude", "label"])
    out_main = os.path.join(saveDir, output_csv)
    df_out.to_csv(out_main, index=False)

    feat_csv = os.path.splitext(output_csv)[0] + "_features.csv"
    out_feat = os.path.join(saveDir, feat_csv)
    pd.DataFrame(feature_rows).to_csv(out_feat, index=False)

    print(f"Wrote main CSV: {out_main}")
    print(f"Wrote features CSV: {out_feat}")
    return df_out



if __name__ == "__main__":
    path       = '/Volumes/homa/Homa/DR_prediction/dataset/'
    img_path   = os.path.join(path, 'DM_DR_preGL')
    csv_fname  = os.path.join(path, 'ztrain_val_test_annotations_filtered.csv') # 'annn.csv') #
    save_path  = path
    df = screen_fundus_from_list(img_path, csv_fname, "aptos_screen.csv", save_path)
    
    
    
    
    
    
    