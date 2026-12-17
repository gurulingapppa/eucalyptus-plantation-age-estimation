# Model evolution

Holdout = 311 labelled farms never used for training or tuning. "Production
sim" = the same farms run through inference using time-series columns only (no
labels or dates). It matched holdout for every model listed.

| # | Model | Task / classes | Key idea | Holdout | Lesson |
|---|-------|----------------|----------|---------|--------|
| 1 | Binary (auto growth-window) | 0–2 yr vs 2+ yr | Savitzky-Golay NDVI growth-start detection, the same at train and inference | **82.3 %** | Binary is easy. Threshold ≈0.35 balances recall to 81 % / 78 % (default 0.5 gives 89 % / 63 %) |
| 2 | All-tasks notebook | 2 / young-only / old-only / 4-class | Shared 743-feature set | 83.3 / 80.2 / 75.9 / 68 % | 4-class is data-limited (only 64 train farms are 3+ yr) |
| 3 | Cascade (gate → sub-models) | 4 classes | 83 % gate, then 80 % / 76 % sub-models | 67.8 % | Gate errors propagate. Ceiling is **79.1 %** even with perfect sub-models, so prefer flat multi-class |
| 4 | Sub-annual bins | [0, 0.7, 1.4, 2.5] yr | Finer age bins | ~58 % | Monthly data can't separate 8- from 10-month farms, so use 1-year bins |
| 5 | v13 / v14-v16 episode models | 5 brackets | Auto-detect planting episode, two-phase backward scan | 64.0 / 64.6 / 63.3 / 63.3 % | Dry-season NDVI dips pass as clearing events; backward scans are fragile |
| 6 | Fusion (regression + stacking) | Young 0–2 / Mature 2–3 / Old 3+ | Regression ensemble fused with classifier, α=0.4 | 78.8 % | **Accuracy paradox:** Mature recall 34.5 %, Old 14.3 %. Headline accuracy came from the 75 % majority class |
| 7 | v3 / v3se (3-class) | Young 0–1 / Mature 1–2 / Old 2+ | SG planting scores, temporal augmentation, 6-model stack + gamma boost | **71.4 %** (recall 67.9 / 71.6 / 77.2) | Balanced classes, honest per-class recall. **But** it was trained only on windows ending Dec 2025: on a May 2026 window, Mature collapsed to ~300 of 14k farms |
| 8 | v14-allseasons | 3-class | 23 windows from 2019 onward | 67.8 % | Windows from 2019–2021 hold only 2–11 labelled farms each, which is noise |
| 9 | **v14-multiwindow** | 3-class | 3 windows (Aug/Dec 2025 + simulated May 2026), label shift −k/12 | **71.7 %** | Best single dynamic model |
| 10 | **v15-seasonal** | 3-class | 14 windows from 2022 onward + season-indicator features + Ridge continuous age | 68.2 % | More windows but weaker alone. Its errors differ from v14's |
| 11 | **Blend v14 + v15** (production) | 3-class | Mean of gamma-boosted probabilities | **73.3 %** (balanced 73.2 %) | +1.6 pt over the best single model. Works at any window end month |
| 11b | Blend, re-checked on re-extracted radar | 3-class | Same bundles; VV/VH/RVI re-processed | 72.7 % | Robust to radar reprocessing, so no retraining needed |
| 11c | Blend with delivery gammas (γ_m = 5.0) | 3-class | Mature multiplier raised after bulk runs | 69.1 % | Deliberate trade-off: Mature share in region A went from 17 % to 32 %. Holdout accuracy cost: −4.2 pt |
