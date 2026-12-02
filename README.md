# Codespace Introduction
This is our entry for the CS 4200 Artificial Intelligence Class Project. It is an application that reads stock history and helps a user decide what stocks to buy and how best to do it.

## How to run
Create a virtual environment for the directory:
```
python -m venv .venv
```
In a virtual environment run:
```
pip install -r requirements.txt
```
Finally run:
```
streamlit run app.py
```

## Test data
`sample_stocks/synthetic_prices.csv` and `sample_stocks/synthetic_news.csv` are **synthetic** (made up) files for testing: 12 tickers, 2019–2024 daily data, and ~100 headlines. Regenerate them with `python generate_sample_data.py`. Replace them with real data for the final submission.

## Pipeline status
| Stage | Module | Status |
|---|---|---|
| Load prices | `data_loader.py` | Done |
| Load news | `news_loader.py` | Done |
| Current portfolio + cash | `portfolio_input.py` | Done |
| Features + continuous forward-return label | `features.py` | Done |
| Date split with embargo, normalization | `splits.py` | Done |
| Neural network with loss curves | `models.py` | Done |
| Model comparison (baseline / forest / network) | | To do |
| LLM sentiment | | To do |
| Rank and allocate | | To do |
| Trade planner (Assignment 1) | | To do |
| LLM explanation (optional) | | To do |

## Modules
- **app.py**: the Streamlit GUI. Model settings live in the sidebar.
- **data_loader.py**: loads and validates the price/volume CSV (Date, Symbol, Close, Volume).
- **news_loader.py**: loads and validates the headline CSV (Date, Symbol, Headline). `summarize_news` gives per-stock counts and flags stocks with no news.
- **portfolio_input.py**: lets the user enter current holdings and cash.
- **features.py**: per-stock features (1/5/20-day returns, 20-day volatility, price vs. 20-day MA, volume ratio) and the label `Close[t+h]/Close[t] - 1`. `latest_rows` returns the most recent row per stock, which is the row we predict on.
- **splits.py**: `split_by_date` makes train/validation/test sets and drops `embargo` trading days at each boundary so no label sees the next set's prices. `FeatureScaler` z-scores using training statistics only.
- **models.py**: `train_network` trains an `MLPRegressor` one epoch at a time (`partial_fit`), records train and validation MSE each epoch, and keeps the best-validation weights. `result.predict(X)` returns expected returns as fractions.

## Session state for the next stages
After training, `app.py` stores these in `st.session_state`:
`training_result`, `split`, `scaler`, `features`, `latest_predictions` (Symbol, Date, Close, Predicted Return), `news`, `current_portfolio`, `available_cash`.