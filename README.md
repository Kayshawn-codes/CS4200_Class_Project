
# CS 4200 Artificial Intelligence Class Project

## Teammates:
- Kayshawn Williams
- Kian Naderi
- Nicholas Garcia

## Introduction

This is our entry for the CS 4200 Artificial Intelligence Class Project. It is an application that reads stock history and news headlines, predicts expected stock returns, builds a goal portfolio, and finds a low-cost sequence of trades.

The application combines concepts from Assignments 1 and 2 with a neural network and LLM sentiment analysis.

## How to Run

Python 3.12 is recommended.

Create a virtual environment:

```bash
python3 -m venv .venv
```

Activate it on macOS or Linux:

```bash
source .venv/bin/activate
```

On Windows:

```bash
.venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the application:

```bash
streamlit run app.py
```

## Test Data

The sample_stocks folder contains:

- synthetic_prices.csv
- synthetic_news.csv

These are synthetic datasets for testing, not actual market data.

The price CSV requires Date, Symbol, Close, and Volume columns.

The news CSV requires Date, Symbol, and Headline columns.

## Offline Mode

No API key is required.

1. Upload the price and news CSV files.
2. Enter and save the current portfolio.
3. Configure the model settings.
4. Keep Enable LLM unchecked.
5. Train the neural network.
6. Compare models.
7. Analyze sentiment.
8. Configure the number of stocks, sentiment weight, and trading fee.
9. Find the optimal trade plan.
10. Generate the written explanation.

In offline mode, sentiment scores default to zero and the explanation uses a predefined template.

## Online LLM Mode

To enable live sentiment analysis and explanations, supply an OpenAI API key through an environment variable before starting Streamlit.

macOS/Linux:

```bash
export OPENAI_API_KEY="your-api-key"
streamlit run app.py
```

Windows PowerShell:

```powershell
$env:OPENAI_API_KEY="your-api-key"
streamlit run app.py
```

Enable the LLM checkbox in the application.

The default model is gpt-5-mini and can be changed using the OPENAI_MODEL environment variable.

API usage may incur charges. Never commit an API key to GitHub.

If an API request fails or a key is unavailable, the application falls back to offline behavior.

Historical sentiment evaluation is limited to 250 unique headline batches per run.

## Project Modules

| File | Purpose |
|---|---|
| app.py | Streamlit graphical user interface |
| data_loader.py | Stock history loading and validation |
| news_loader.py | News loading and validation |
| portfolio_input.py | Current holdings and cash input |
| features.py | Historical features and forward-return labels |
| splits.py | Chronological splitting and normalization |
| models.py | Neural network training and loss tracking |
| model_comparison.py | Baseline, Random Forest, and ANN comparison |
| sentiment.py | LLM headline sentiment scoring |
| sentiment_model.py | Seven-feature ANN and sentiment comparison |
| ranking.py | Stock ranking and portfolio allocation |
| trade_planner.py | A* search for legal trades |
| explanation.py | Online and offline trade plan explanations |
| generate_sample_data.py | Synthetic dataset generation |

## Data Leakage Prevention

- Historical features use data strictly before the prediction date.
- Data is split chronologically into training, validation, and test sets.
- The embargo should be at least as long as the forward-return horizon.
- Normalization statistics are calculated from training data only.
- News headlines must precede the prediction date.
- Neural network weights are selected using validation loss.

## Trading Rules

- Allowed trade sizes are 1, 10, and 100 shares.
- A fixed fee is charged for every trade.
- Cash cannot become negative.
- Short selling is not allowed.
- Goal portfolios contain whole shares.
- Allocation reserves funds for estimated trading fees.
- The planner displays the actual fees and running cash balance.

## Testing

The application has been tested end-to-end in offline mode using the synthetic datasets.

Testing included:

- Model comparison on held-out test data.
- Neutral sentiment and zeroed-sentiment comparison.
- Portfolio allocation starting with cash only.
- Portfolio allocation with existing holdings.
- Buying and selling stocks.
- Trade fee and cash balance calculations.
- Written explanations.

Live API integration and evaluation using real historical news remain to be verified.

This project is intended for educational purposes.
