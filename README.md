# BERT Sentiment Analyzer

A three-class (Negative / Neutral / Positive) sentiment classifier made by fine-tuning
`bert-base-uncased` on TweetEval, with a seven-page Streamlit dashboard.

**Test results:** 70.3% accuracy, 0.700 macro F1, 0.710 macro recall on 12,284 unseen tweets.

## Problem statement

Short social-media text is informal, noisy and often ambiguous. Counting positive and negative words
misses negation ("not good"), context and tone. The task is to label each text with its sentiment
using a model that reads words in context.

## Objectives

- Fine-tune a pre-trained BERT model on a real, public sentiment dataset.
- Evaluate it honestly on data never used for training or model selection.
- Study its real mistakes.
- Offer single-text and batch prediction in an interactive dashboard.

## Technologies

Python 3.10+ (developed on 3.11), PyTorch, Hugging Face Transformers and Datasets, scikit-learn,
pandas, NumPy, Matplotlib, Seaborn, Plotly, Streamlit, pytest.

## Installation

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows   (Linux/macOS: source .venv/bin/activate)
pip install -r requirements.txt
```

## Execution

```bash
python -m src.dataset      # optional: download and explore the data
python -m src.train        # fine-tune (hours on CPU); add --resume after an interruption
python -m src.evaluate     # test-set metrics, graphs and error analysis
streamlit run app.py       # dashboard at http://localhost:8501
pytest                     # tests
```

The app only loads the saved model from `models/best/`; it never trains. Without a trained model the
prediction pages say how to train one and make no predictions.

### Hardware and memory

| | |
|---|---|
| Trained on | Intel i5-11300H laptop (4 cores), 16 GB RAM, no CUDA GPU |
| Training time | about 6 hours (epoch 1: 200 min, epoch 2: 169 min) |
| Disk | about 440 MB saved model, 440 MB BERT download, plus the Python packages; 1.3 GB temporary resume file during training |
| Memory (estimate, not measured) | about 4 GB free for training, about 2 GB for the app |

A CUDA GPU is detected and used automatically and is far faster. For CPU-only machines you can lower
`--batch-size` if memory is short. `--resume` restarts from the last completed epoch.
The first run needs an internet connection to download the data and the base model.

## Dataset

[`cardiffnlp/tweet_eval`](https://huggingface.co/datasets/cardiffnlp/tweet_eval), configuration
`sentiment`, official splits. Labels: 0 = Negative, 1 = Neutral, 2 = Positive.

| Split | Samples | Negative | Neutral | Positive |
|---|---|---|---|---|
| Train | 45,615 | 7,093 | 20,673 | 17,849 |
| Validation | 2,000 | 312 | 869 | 819 |
| Test | 12,284 | 3,972 | 5,937 | 2,375 |

There is no missing or empty text. Training data has 26 exact duplicate rows, which are dropped
(45,589 rows used). No validation or test text also appears in training.

![Class distribution](outputs/graphs/class_distribution.png)

## Preprocessing

1. Validate the text; turn HTML entities back into characters; replace links with `http` and mentions
   with `@user` (the TweetEval convention); collapse spaces.
2. Tokenise with BERT's WordPiece tokenizer, truncating at 128 tokens.
3. Pad each batch to its longest sequence and build the attention mask.

Stemming and stop-word removal are deliberately not used.

## Transformer and BERT

A **Transformer** processes all tokens at once using **self-attention**: each token scores every other
token and takes a weighted mix of their representations, with several attention heads in parallel.
**BERT** is a stack of Transformer encoder layers pre-trained on large text collections to predict
masked words from both directions. `bert-base-uncased` has 12 layers, 12 heads, hidden size 768 and
about 110 million parameters.

```
Text -> WordPiece tokens -> BERT encoder (12 layers) -> [CLS] vector (768)
     -> dropout -> linear layer (768 -> 3) -> softmax -> sentiment
```

## Training

| Setting | Value |
|---|---|
| Model | `BertForSequenceClassification`, 3 labels, all layers trained |
| Optimizer | AdamW, learning rate 2e-5, weight decay 0.01 |
| Schedule | linear warm-up (10% of steps), then linear decay |
| Batch size / epochs / max length | 16 / 2 / 128 |
| Gradient clipping | 1.0 |
| Model selection | highest validation macro F1 |

| Epoch | Training loss | Validation loss | Validation accuracy | Validation macro F1 |
|---|---|---|---|---|
| 1 | 0.684 | 0.606 | 73.8% | 0.722 |
| 2 (saved) | 0.465 | 0.632 | 75.2% | 0.735 |

Validation loss rose a little in epoch 2 while accuracy and F1 improved. This is an early sign of
over-fitting, so more epochs are unlikely to help.

![Loss curves](outputs/graphs/loss_curves.png)

## Evaluation

The test split is scored once with the saved model. Reported: accuracy, per-class precision, recall
and F1, macro and weighted averages, and the confusion matrix. TweetEval ranks this task by macro
recall. Files are written to `outputs/`.

## Results

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| Negative | 0.713 | 0.740 | 0.726 | 3,972 |
| Neutral | 0.722 | 0.672 | 0.696 | 5,937 |
| Positive | 0.645 | 0.717 | 0.679 | 2,375 |
| **Macro average** | 0.694 | 0.710 | **0.700** | 12,284 |
| Weighted average | 0.704 | 0.703 | 0.703 | 12,284 |

Accuracy is **70.3%**; always guessing the most common class gives 48.3%.

![Confusion matrix](outputs/graphs/confusion_matrix.png)

## Misclassification analysis

3,653 test tweets are misclassified. 95% of those errors involve the Neutral class; only 171 confuse
Negative with Positive. Figurative language, sarcasm, missing outside context, mixed emotions and
debatable labels all appear among them. Examples and caveats are in
[outputs/reports/error_analysis.md](outputs/reports/error_analysis.md). `python -m src.evaluate`
writes every error to `outputs/misclassified/misclassified.csv`, also downloadable in the app.

## Screenshots

| Home | Sentiment analyzer |
|---|---|
| ![Home](outputs/screenshots/1_home.png) | ![Analyzer](outputs/screenshots/2_analyzer.png) |
| **Batch analysis** | **Dataset explorer** |
| ![Batch](outputs/screenshots/3_batch.png) | ![Dataset](outputs/screenshots/4_dataset.png) |
| **Model performance** | **Misclassification** |
| ![Performance](outputs/screenshots/5_performance.png) | ![Errors](outputs/screenshots/6_errors.png) |
| **About BERT** | |
| ![About](outputs/screenshots/7_about.png) | |

## Project structure

```
app.py            navigation entry point       src/dataset.py            download and exploration
config.py         paths and settings           src/preprocessing.py      cleaning, tokenising, batching
ui.py             shared Streamlit helpers     src/model.py              build, load, device
pages/            seven dashboard pages        src/train.py              fine-tuning loop
tests/            unit and integration tests   src/evaluate.py           test metrics and graphs
models/, data/    local only (not in git)      src/predict.py            single and batch inference
outputs/          reports, graphs, screenshots src/misclassification.py  error analysis
```

## Limitations

- Trained on English tweets from a particular period; reviews, emails or long documents may do worse.
- Only the first 128 tokens of a text are read.
- Sarcasm, irony and facts the text does not state are often missed.
- Softmax confidence is not calibrated: 716 errors were made with at least 90% confidence.
- Batch analysis in the app is limited to 5,000 rows per file.
- One training run with one random seed; no hyperparameter search.
