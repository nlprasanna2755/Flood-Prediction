# Flood Map Predictor (interactive app)

An interactive Streamlit app for the OELP flood prediction project. Give it a hydrograph workbook, choose a model, and it predicts the flood-depth map. It also animates the flood filling up and includes a dashboard with the standard leave-one-event-out (LOEO) validation results.

| Model | Mean LOEO CSI | Type |
|-------|---------------|------|
| **Classical Fill-Order** (best) | **0.934** | Rule-based fill order |
| U-Net Fill-Order | 0.919 | Deep learning |

---

## 1. How to run

From the project folder (`OELP_Batch2_prasanna_venkat`):

```bash
pip install -r app/requirements_app.txt
streamlit run app/flood_app.py
```

The app opens at http://localhost:8501 (open it yourself if the browser doesn't). Stop it with `Ctrl+C` in the terminal.

**Timing**

- First load: a few seconds (reads the eight historical maps).
- First U-Net prediction: about 15 s while the network's input layers are built; later runs are faster.
- Classical prediction: about 1 s.

---

## 2. What the app does

The sidebar switches between two pages.

### Page 1 — Predict a Flood

Three steps:

1. **Upload** a hydrograph workbook in the same layout as `Hydrographs_excel_sheets/*_RR.xlsx` (`.xlsx` or `.xls`). The app checks the file and explains what is wrong if something is off:
   - needs a sheet `Thiruneermalai` (date/time, Thiruneermalai and Adhanur discharge) and a sheet `Chembarambakam Inflow` (reservoir release)
   - needs a timestamp column and at least 12 hourly values
   - if a station series is missing, the app warns you and uses the features that are available (a missing Adhanur series may reduce accuracy)
2. **Choose a model:** Classical Fill-Order or U-Net Fill-Order.
3. **Press Run Prediction.**

Results appear in this order:

| Section | What you see |
|---------|--------------|
| **Prediction summary** | Cards for predicted flooded area (km²), flood volume (Mm³), maximum depth (m) and the model used. A warning appears if the flood is larger or smaller than every historical event (outer edge less certain). |
| **Flood Filling Animation** | 24 frames that play once and stop on the final map, with a synchronised area chart, a Replay button and a slider. Frames follow the selected model's own fill ranking (classical rule or U-Net cell probabilities), so the flood grows from the river channel to exactly the predicted extent. |
| **Predicted Flood Depth Map** | Interactive map with a depth legend in metres (hover to read depth). Grey marks land flooded in at least one historical event. The display groups 3 × 3 cells; downloads keep the full 10 m grid. |
| **Download** | *Prepare ESRI ASCII rasters for download*, then *Download predicted rasters (zip)*. The zip holds `predicted_composite.txt`, `predicted_fluvial.txt`, `predicted_chem.txt`, `predicted_adhanur.txt` and `predict_meta.json`. |
| **Prediction details** (expandable) | Model used, area, wet cells, max depth, volume, regime, the size formula, output-file and grid information, and the extracted hydrograph features. |

If you change the file or the model after running, the app asks you to press **Run Prediction** again.

### Page 2 — Results Dashboard

Precomputed leave-one-event-out validation (independent of any upload). Each historical flood is predicted by a model that never saw it.

- performance cards and a metrics table for both models (CSI, precision, recall, depth MAE / RMSE, volume error)
- mean CSI chart
- CSI for each of the eight held-out years
- observed map next to both models' predictions, with difference maps, for any held-out year
- key observations

---

## 3. Files the app uses

All files already live in the project.

| Purpose | Location |
|---------|----------|
| Code | `src/forward_v4/engine.py`, `unet.py`, `fillorder.py`, `common.py` |
| Historical maps | `cache/forward_v3/packed_*.npz` |
| Historical hydrograph features | `results/forward_v3/hydro_features.csv` |
| Dashboard data | `results/forward_v4/tables/` (`v4_summary.csv`, `v4_csi_by_event.csv`) and `results/forward_v4/figures/` |
| U-Net weights (held-out tests) | `cache/forward_v4/unet_<year>.pt` |
| U-Net weights (new hydrographs) | `cache/forward_v4/unet_all.pt` |

To retrain `unet_all.pt` (about 11 minutes on CPU):

```bash
python3 scripts/forward_v4/05_train_unet_all.py
```

The v3 cache and feature table are produced by `python3 run_forward_v3.py`; the v4 tables and per-year weights come from `scripts/forward_v4/` (see the main `README.md`).

---

## 4. Troubleshooting

| Problem | What to check |
|---------|---------------|
| U-Net option is disabled | PyTorch is not installed (`pip install torch`), or `cache/forward_v4/unet_all.pt` is missing. The classical model still works. The app states the reason. |
| "not in the expected hydrograph format" | Sheet names and columns must match the files in `Hydrographs_excel_sheets/`. |
| Missing-file error on start | Run `python3 run_forward_v3.py` (cache and hydro features) and the v4 scripts first. |
| Port already in use | `streamlit run app/flood_app.py --server.port 8502` |

---

