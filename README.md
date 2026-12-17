# Tomato Leaf Disease Diagnostic System

A multimodal machine learning diagnostic system for detecting and classifying tomato leaf diseases. It combines a **Vision Transformer (ViT-B/16)** for leaf image analysis with **TabNet** for tabular feature modeling, fused through a meta-classifier and deployed as an interactive **Streamlit** web application.

## Repository Structure

- `app.py` — Streamlit web application for running predictions.
- `Set_Conference.ipynb` — Main notebook for training and evaluating the ViT-B/16 visual model and multimodal pipeline.
- `Tabnet.ipynb` — Notebook for training the TabNet model on tabular features.
- `multimodal_meta_classifier.joblib` — Trained meta-classifier combining multimodal predictions.
- `tabnet_tomato_model.zip` — Saved TabNet model artifact.
- `Tomato_YLCV_Diagnostic_System_IEEE.md` — Project documentation / paper draft.

## Setup & Installation

1. **Clone the repository:**
   ```bash
   git clone [https://github.com/Lavanya473/Set_Project.git](https://github.com/Lavanya473/Set_Project.git)
   cd Set_Project
   ```
