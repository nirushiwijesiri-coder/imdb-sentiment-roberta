# IMDb Sentiment Classification with RoBERTa

Fine-tuning `roberta-base` for binary sentiment analysis (positive vs. negative movie reviews) on the Stanford IMDb dataset using PyTorch and Hugging Face `transformers` in Google Colab.

## Overview

The notebook (`RoBERTa_IMDB_Sentiment_Classification.ipynb`) covers the full workflow:

* Downloads and extracts the Stanford IMDb dataset (`aclImdb_v1.tar.gz`) and builds training and test DataFrames (25,000 reviews each, balanced across positive and negative labels).
* Cleans HTML `<br>` tags and extra whitespace from review text.
* Splits the training set into training (20,000), validation (2,500), and local held-out test (2,500) subsets using stratified sampling.
* Tokenizes text with `RobertaTokenizerFast` (`roberta-base`, `max_length=384`, truncation and padding).
* Fine-tunes `RobertaForSequenceClassification` over 3 epochs (`learning_rate=2e-5`, `adam_epsilon=1e-6`, batch size 16) using Hugging Face `Trainer`.
* Evaluates on both the local held-out test split and the official 25,000-sample Stanford test set, saving model and tokenizer artifacts to `./fine_tuned_roberta`.

## Results (Official 25k Test Set)

* **Accuracy:** 0.9511
* **F1 Score:** 0.9514
* **Precision:** 0.9466
* **Recall:** 0.9562

### Confusion Matrix

| Actual \ Predicted | Negative | Positive |
| :--- | :---: | :---: |
| **Negative** | 11,826 | 674 |
| **Positive** | 548 | 11,952 |

## Running the Notebook

1. Open `RoBERTa_IMDB_Sentiment_Classification.ipynb` in **Google Colab**.
2. Enable a GPU runtime (the notebook ran on a CUDA GPU).
3. Run the cells sequentially to download the dataset, train the model, and view evaluation metrics.
```[cite: 2]

If you want to make any tweaks—such as adding a table of the per-epoch validation metrics or noting that `warmup_ratio` was commented out in `TrainingArguments`—let me know and we can adjust it[cite: 2].
