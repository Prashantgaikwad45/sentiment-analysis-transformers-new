# Sentiment Analysis with Transformers

A compact Python project exploring text sentiment classification using **Hugging Face Transformers**, **PyTorch**, **Datasets**, and **Streamlit**.

## Project Structure
```text
├── app.py             # Streamlit web UI (uses default Hugging Face sentiment pipeline)
├── src/
│   ├── train.py       # Fine-tunes distilbert-base-uncased on an IMDb subset -> saves to model/
│   └── predict.py     # Interactive CLI predictor loading the local model/ directory
├── requirements.txt   # Unpinned Python dependencies
└── .gitignore         # Excludes model/, results/, and weight files
```

## Setup & Usage

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. *(Optional)* Fine-tune DistilBERT on a subset of the IMDb dataset (2,000 training / 500 evaluation samples, 1 epoch, batch size 8):
   ```bash
   python src/train.py
   ```
   Saves the trained model and tokenizer to `model/`.
3. Run the CLI predictor against your locally trained `model/`:
   ```bash
   python src/predict.py
   ```
4. Launch the Streamlit web app:
   ```bash
   streamlit run app.py
   ```

## Current Limitations & Notes
- **`app.py` vs `src/train.py`:** `app.py` calls `pipeline("sentiment-analysis")` without a model path, so it currently runs Hugging Face's default pretrained sentiment checkpoint rather than the fine-tuned `model/` saved by `src/train.py`.
- `src/train.py` does not call `trainer.evaluate()` or log accuracy/F1 metrics.
- `src/predict.py` runs an infinite `while True:` loop (exit with `Ctrl+C`) and expects `model/` to exist beforehand.
- Package versions in `requirements.txt` are currently unpinned.
