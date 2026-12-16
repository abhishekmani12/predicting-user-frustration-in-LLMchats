# Predicting User Frustration in LLM Chats

Given only the conversation history so far (across ChatGPT, Claude, Gemini, Grok, and Perplexity), this project predicts whether the user will show frustration in their next 3 messages.


### Main Notebooks:

- **`01_eda_emotion_trajectory_and_targets.ipynb`** — Explores turn-by-turn emotion trajectories (`Turns 1 -> 6`), checks duplicates/gaps, defines the future friction target (max friction $\ge 0.30$ in the next 3 turns), and checks early user/AI cues. Uses `all_platforms_prompt_response_keywords.csv`.
- **`02_fixed_window_baselines_and_models.ipynb`** — Builds `clean_first3_next3.parquet` and runs 5-fold cross-validation (`First 3 -> Next 3` turns) comparing baselines (`Dummy`, `Persistence`, `Emotion LogReg`) against `TF-IDF LogReg`, `SVD LogReg`, `Calibrated LinearSVM`, `HistGB`, and `ComplementNB`.
- **`03_sliding_window_models_and_depth_ablation.ipynb`** — Tests sliding checkpoints (`k = 3, 6, 9, ... -> next 3 turns`), runs a depth-feature ablation on `HistGB`, evaluates `ComplementNB`, and tunes regularized `HistGB` models. Uses `./datasets/clean_sliding_k3.parquet`.
- **`04_neural_gpu_colab_m4.ipynb`** — **Ran on Google Colab (T4 GPU).** Trains `all-MiniLM-L6-v2` + BiGRU and fine-tunes `distilroberta-base` blended with `HistGB` (`m4_v2_blend`) on `clean_sliding_k3_turns.parquet`, then exports the final `final_m4_v2_blend_bundle`.
- **`05_feature_ablation.ipynb`** — Measures how much each feature group (emotions, behavioral/depth cues, text TF-IDF/SVD, and neural blend) helps for both fixed and sliding windows.
- **`06_poster_visualizations.ipynb`** — Generates the viz charts used on the project poster.

### Preprocessing & Initial EDA (`EDA&Preprocessing/`)

- **`EDA&Preprocessing/EDA&Preprocessing-1.ipynb`** — **Ran on Google Colab (T4 GPU).** Cleans raw platform CSVs from Google Drive, scores user prompts with `SamLowe/roberta-base-go_emotions`, pairs prompt/response turns, and scores AI politeness with `chuxin-h/politeness-roberta`.
- **`EDA&Preprocessing/EDA&Preprocessing-2.ipynb`** — Runs Sweetviz profiling and extracts keywords with `KeyBERT` (`BAAI/bge-small-en-v1.5`) to create `all_platforms_prompt_response_keywords.csv`.
- **`EDA&Preprocessing/SWEETVIZ_REPORT.html`** — Pre-generated interactive Sweetviz HTML report.

### Streamlit App (`app/`)

> Note: The Streamlit UI theming (`app/theme.css` and HUD styling) was created using AI.

- **`app/streamlit_app.py`** — Main Streamlit UI to browse 20 held-out test chats, switch between models (`Sliding Window` and `Fixed Window`), and inspect live friction predictions.
- **`app/inference.py`** — Loads saved `joblib` models and the `DistilRoBERTa + HistGB` blend bundle, builds turn/behavioral features, and computes risk scores.
- **`app/charts.py`** — Plotly charts for the risk meter, turn-by-turn risk trajectory, and all-models comparison.
- **`app/theme.css`** — Dark amber HUD CSS styling (created using AI).
- **`app/test_scenarios.json`** — 20 held-out test conversations across all 5 LLM platforms with ground-truth labels and emotion scores.

### Datasets (`datasets/`)

Large files that don't fit in Git are stored as `.txt` files containing Google Drive download links. Raw platform CSVs from `EDA&Preprocessing-1.ipynb` are not included in this repo.

- **`Raw Dataset Link`** - https://huggingface.co/datasets/sharechat-corpus/ShareChat
- **`datasets/clean_first3_next3.parquet`** — Included (~81 MB). Fixed-window dataset (`First 3 -> Next 3`).
- **`datasets/clean_sliding_k3_turns.parquet`** — Included (~98 MB). Sliding-window turn dataset (`50,650` windows) used in `04_neural_gpu_colab_m4.ipynb`.
- **`datasets/clean_sliding_k3.parquet.txt`** — Google Drive link for `clean_sliding_k3.parquet` (needed for `03`, `05`, `06`).
- **`datasets/all_platforms_prompt_response_keywords.csv.txt`** — Google Drive link for `all_platforms_prompt_response_keywords.csv` (~1.40 GiB, needed for `01` or rebuilding parquets from scratch).

### Saved Models (`saved_models/`)

- **`saved_models/fixed_window/`** — Preprocessor, `metadata.json`, and classical `.joblib` models (`b3_emotion_logreg`, `complement_nb`, `m1_logreg_tfidf`, `m1_v2b_logreg_svd`, `m2_calibrated_linearsvm`, `m3_histgb`).
- **`saved_models/sliding_window/`** — Preprocessor, `metadata.json`, and classical `.joblib` models (`b3_emotion_logreg`, `complement_nb`, `m1_logreg_tfidf`, `m2_calibrated_linearsvm`, `m3_histgb`, `m3_reg_v2_histgb`, `m3_no_depth_ablation_histgb`).
- **`saved_models/sliding_window/final_m4_v2_blend_bundle/`** — Saved `HistGB` model, tokenizer/config files, and `transformer/model.safetensors.txt` (Google Drive link for the fine-tuned DistilRoBERTa `model.safetensors` weights).

---

## Requirements & Environments

- **Python:** `3.11+`
- **Local environment:** Local runs were executed in a **Miniforge / Miniconda** conda environment.
- **scikit-learn version:** Use **`scikit-learn>=1.6,<1.7`** when loading the saved `.joblib` models or running the Streamlit app (`app/inference.py` includes a pickle bridge for scikit-learn `1.6.x`).

### 1. Streamlit App Environment
```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate

pip install "scikit-learn>=1.6,<1.7" joblib numpy pandas scipy streamlit plotly torch transformers safetensors
```

### 2. Notebooks `01`, `02`, `03`, `05`, `06` (Local CPU)
```bash
pip install "scikit-learn>=1.6,<1.7" joblib numpy pandas scipy pyarrow plotly matplotlib jupyter
```

### 3. Preprocessing & Neural GPU Notebooks (`EDA&Preprocessing/`, `04_neural_gpu_colab_m4.ipynb`)
```bash
pip install torch transformers datasets sentence-transformers keybert sweetviz seaborn tqdm scikit-learn joblib pyarrow pandas numpy
```

---

## Where Google Colab Was Used

- **`EDA&Preprocessing/EDA&Preprocessing-1.ipynb`** — Used a Colab T4 GPU (FP16) with Google Drive mounted at `/content/drive/MyDrive/ShareChat_dataset/` to label raw CSVs with GoEmotions and politeness models.
- **`04_neural_gpu_colab_m4.ipynb`** — Used a Colab T4 GPU (FP16 mixed precision) with Google Drive mounted at `/content/drive/MyDrive/sharechat-slidingwindow` to generate MiniLM embeddings, run 5-fold `distilroberta-base` + `HistGB` training, and export `final_m4_v2_blend_bundle`. To rerun it on Colab, upload `datasets/clean_sliding_k3_turns.parquet` to your Drive folder and update `DRIVE_DIR`.
- **`02_fixed_window_baselines_and_models.ipynb`** (along with `01`, `05`, `06`) — Has an "Open in Colab" badge / Colab metadata, but runs fine locally on CPU.
- **Cluster alternative:** As an alternative to Google Colab, GPU workloads were also run on the **Great Lakes** cluster.

---

## How to Run

### Run the Streamlit App

1. Open `saved_models/sliding_window/final_m4_v2_blend_bundle/transformer/model.safetensors.txt`, download `model.safetensors` from the Drive link, and place it inside `saved_models/sliding_window/final_m4_v2_blend_bundle/transformer/`. *(Required for the default `Blended Model (DistilRoBERTa + HistGB)`; the classical `.joblib` models work without it.)*
2. Start the app from the repo root:
   ```bash
   streamlit run app/streamlit_app.py
   ```

### Run the Notebooks

1. Download any external datasets you need from the `.txt` Drive links in `datasets/` (`clean_sliding_k3.parquet.txt` for `03`/`05`/`06`, and `all_platforms_prompt_response_keywords.csv.txt` for `01`).
2. **Path note:** Notebooks `01`, `02`, `05`, and `06` look for `.parquet` / `.csv` files in the current working directory, while `03` looks inside `./datasets/`. Copy/symlink the files where needed or update the file path at the top of the notebook.
3. Launch Jupyter:
   ```bash
   jupyter notebook
   ```

#
