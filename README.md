# NeuroScan AI — Brain MRI Classifier

## Quick Setup
1. Repo ke root folder mein apni model file rakhein (preferred: `brain_tumor_model.keras`).
   - Agar model **100 MB se bada** hai to GitHub Release / direct URL ko Streamlit Cloud **Secrets** mein add karein:
     ```toml
     MODEL_URL = "https://your-direct-download-link/brain_tumor_model.keras"
     ```
2. `class_names.json` ko apne training dataset ke order ke mutabiq check karein.
3. Streamlit Cloud par **Manage app → Clear cache** (agar available ho) aur **Reboot app** karein.

> Educational project only — not for medical diagnosis.
