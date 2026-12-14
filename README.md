# Flipkart Review Sentiment and Aspect Mining

An end-to-end NLP project that analyzes Flipkart product reviews, predicts overall sentiment, extracts aspect-level opinions, and summarizes complaint patterns by product.

The notebook combines traditional machine learning, a fine-tuned transformer, rule-based NLP, optional Anthropic LLM extraction, label-quality checks, and a Streamlit dashboard.

## Features

- Downloads and preprocesses the Flipkart review dataset from Kaggle
- Cleans review text while preserving negation and emoji cues
- Compares sentiment models:
  - Star-rating heuristic
  - TF-IDF with Logistic Regression
  - Fine-tuned `distilbert-base-uncased`
- Uses balanced class weights and group-aware train/validation/test splits
- Identifies potentially mislabelled reviews with Cleanlab
- Extracts aspect-level sentiments for quality, delivery, packaging, price, size and fit, performance, battery, and customer support
- Supports both a rule-based extractor and an optional Claude-based extractor
- Generates product-level complaint summaries and evidence-backed action lists
- Includes a Streamlit dashboard for exploring negative aspect patterns

## Notebook

The complete project is in [`Capestone_final.ipynb`](Capestone_final.ipynb).

The workflow is organized into these stages:

1. Install dependencies and configure the environment.
2. Download the Kaggle dataset and standardize columns.
3. Clean and explore review text, ratings, and sentiment labels.
4. Create group-aware data splits to reduce duplicate-text leakage.
5. Train and compare sentiment classification baselines.
6. Use Cleanlab to identify likely label issues.
7. Run rule-based and optional LLM aspect extraction.
8. Create a 120-review annotation template for aspect evaluation.
9. Aggregate extracted mentions into product-level summaries.
10. Generate evidence-backed category insights and export model artifacts.
11. Launch an interactive Streamlit dashboard.

## Dataset

The notebook downloads the public Kaggle dataset:

**Flipkart Product Customer Reviews Dataset**
https://www.kaggle.com/datasets/niraliivaghani/flipkart-product-customer-reviews-dataset

The dataset is loaded and standardized in the notebook. Common input fields include product name, rating, review text, summary text, and sentiment.

## Run in Google Colab

Google Colab is the recommended environment because the notebook includes Colab setup for Kaggle and optional Anthropic credentials.

1. Upload `Capestone_final.ipynb` to Google Colab.
2. For a faster transformer run, select **Runtime > Change runtime type > T4 GPU**.
3. Run the notebook cells from top to bottom.
4. When prompted by KaggleHub, authenticate with your Kaggle account.
5. Run all model and aspect-mining cells to generate artifacts.
6. Run the dashboard setup cell to launch Streamlit.

### Optional Anthropic API setup

The LLM-based aspect extractor is optional. The notebook remains runnable with the rule-based extractor if no API key is configured.

In Colab:

1. Open **Secrets** from the left sidebar.
2. Add `ANTHROPIC_API_KEY`.
3. Enable notebook access for the secret.

You may also set the API key directly in the environment. A different Anthropic model can be selected with `ANTHROPIC_MODEL`.

## Run locally

The notebook can be converted or opened in Jupyter, but the project is primarily designed for Google Colab.

```bash
python -m pip install jupyter
jupyter notebook
```

Open `Capestone_final.ipynb`, then run the setup and pipeline cells.

For KaggleHub, configure Kaggle API credentials before downloading the dataset. Install the notebook's dependencies by running the first cell.

## Generated artifacts

The notebook creates an `artifacts/` directory containing outputs such as:

- `model_comparison.csv`
- `label_issues_for_review.csv`
- `sentiment_lr.joblib`
- `bert_sentiment/` fine-tuned transformer files
- `aspect_labelling_sheet.csv`
- `aspect_extraction_evaluation.csv`
- `aspect_mentions_rule_based.csv`
- `aspect_summary_per_product.csv`
- `category_manager_action_list.csv`

The dashboard is generated as `app.py` and reads product summaries from `artifacts/aspect_summary_per_product.csv`.

## Results and limitations

- Model selection is based on validation macro-F1, with a final held-out test report.
- Neutral sentiment is expected to be harder to classify and may have lower F1 than positive or negative classes.
- Cleanlab outputs are suspicious-label candidates, not confirmed corrections.
- Dropping or pseudo-relabeling Cleanlab findings is kept as an experiment and not silently applied to the production candidate.
- Aspect extraction is initially rule-based and may miss context or ambiguous language.
- Product complaint patterns are exploratory until supported by human-labelled evaluation.
- The project should not be used for automated seller or product decisions without human review and representative ground-truth data.

## Main dependencies

- Python
- pandas and NumPy
- scikit-learn
- Hugging Face Transformers and Datasets
- PyTorch
- Cleanlab
- VADER Sentiment
- KaggleHub
- Anthropic SDK
- Streamlit
- Matplotlib and Seaborn
