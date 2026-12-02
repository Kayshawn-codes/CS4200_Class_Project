import hashlib

import altair as alt
import pandas as pd
import streamlit as st

from data_loader import StockHistoryError, load_stock_history
from features import (
    FEATURE_COLUMNS,
    TARGET_COLUMN,
    build_features,
    labeled_rows,
    latest_rows,
)
from models import ModelSettingsError, parse_hidden_layers, train_network
from news_loader import NewsSourceError, load_news, summarize_news
from splits import (
    FeatureScaler,
    SplitError,
    default_split_dates,
    normalization_check,
    split_by_date,
)
from portfolio_input import (
    PortfolioInputError,
    build_portfolio_options,
    validate_current_portfolio,
)


st.set_page_config(
    page_title="Stock Analysis and Trade Planner",
    page_icon="📈",
    layout="wide",
)

st.title("Stock Analysis and Trade Planner")
st.caption(
    "Upload historical closing-price and volume data to begin."
)


@st.cache_data(show_spinner=False)
def load_cached_history(file_bytes: bytes) -> pd.DataFrame:
    """
    Cache the cleaned DataFrame so Streamlit does not parse the same
    uploaded file again after every interface interaction.
    """
    return load_stock_history(file_bytes)


@st.cache_data(show_spinner=False)
def load_cached_news(file_bytes: bytes) -> pd.DataFrame:
    return load_news(file_bytes)


@st.cache_data(show_spinner="Building features...")
def build_cached_features(
    history: pd.DataFrame,
    horizon: int,
) -> pd.DataFrame:
    return build_features(history, horizon)


def loss_chart(loss_history: pd.DataFrame) -> alt.Chart:
    """
    Line chart of train and validation loss whose y-axis zooms to the
    range the losses actually cover, so small changes are visible.
    """
    long_form = loss_history.melt(
        id_vars="Epoch",
        value_vars=["Train Loss", "Validation Loss"],
        var_name="Set",
        value_name="MSE",
    )
    low = long_form["MSE"].min()
    high = long_form["MSE"].max()
    padding = max((high - low) * 0.1, 1e-6)

    return (
        alt.Chart(long_form)
        .mark_line(point=len(loss_history) <= 60)
        .encode(
            x=alt.X("Epoch:Q", title="Epoch"),
            y=alt.Y(
                "MSE:Q",
                title="MSE (percent return²)",
                scale=alt.Scale(
                    zero=False,
                    domain=[low - padding, high + padding],
                ),
            ),
            color=alt.Color("Set:N", title=None),
            tooltip=["Epoch", "Set", alt.Tooltip("MSE:Q", format=".3f")],
        )
        .properties(height=380)
    )


price_upload_column, news_upload_column = st.columns(2)

uploaded_file = price_upload_column.file_uploader(
    "Upload stock price history",
    type=["csv"],
    help=(
        "The CSV must contain Date, Symbol, Close, and Volume columns. "
        "Dates must use YYYY-MM-DD."
    ),
)

uploaded_news = news_upload_column.file_uploader(
    "Upload news / headline source",
    type=["csv"],
    help=(
        "The CSV must contain Date, Symbol, and Headline columns. "
        "Extra columns such as Source are kept."
    ),
)

if uploaded_file is None:
    st.info("Upload a stock-history CSV to continue.")
    st.stop()


file_bytes = uploaded_file.getvalue()

try:
    history = load_cached_history(file_bytes)
except StockHistoryError as error:
    st.error(f"Stock-history validation failed: {error}")
    st.stop()

history_signature = hashlib.sha256(file_bytes).hexdigest()

if (
    st.session_state.get("history_signature")
    != history_signature
):
    # The user uploaded a different history file. Any previously
    # confirmed portfolio may contain symbols from the old file.
    st.session_state["history_signature"] = history_signature
    st.session_state.pop("current_portfolio", None)
    st.session_state.pop("available_cash", None)


# Save it in session state for later stages of the pipeline.
st.session_state["stock_history"] = history

symbols = sorted(history["Symbol"].unique())
minimum_date = history["Date"].min()
maximum_date = history["Date"].max()

st.success(
    f"Successfully loaded {uploaded_file.name}."
)

stock_column, row_column, start_column, end_column = st.columns(4)

stock_column.metric(
    "Number of stocks",
    len(symbols),
)

row_column.metric(
    "Number of rows",
    f"{len(history):,}",
)

start_column.metric(
    "First date",
    minimum_date.strftime("%Y-%m-%d"),
)

end_column.metric(
    "Last date",
    maximum_date.strftime("%Y-%m-%d"),
)

st.subheader("Available stocks")
st.write(", ".join(symbols))

st.subheader("History preview")

preview = history.copy()
preview["Date"] = preview["Date"].dt.strftime("%Y-%m-%d")

st.dataframe(
    preview,
    width="stretch",
    hide_index=True,
)

with st.expander("Validation summary"):
    st.write("Required columns were found.")
    st.write("All dates use the expected format.")
    st.write("All closing prices are greater than zero.")
    st.write("All volumes are nonnegative whole numbers.")
    st.write("No duplicate stock/date pairs were found.")

# ---------------------------------------------------------------------
# News source
# ---------------------------------------------------------------------

st.subheader("News source")

if uploaded_news is None:
    st.info(
        "No news file uploaded yet. It is needed later for the LLM "
        "sentiment stage."
    )
    st.session_state.pop("news", None)
else:
    try:
        news = load_cached_news(uploaded_news.getvalue())
    except NewsSourceError as error:
        st.error(f"News validation failed: {error}")
        st.session_state.pop("news", None)
    else:
        st.session_state["news"] = news
        news_info = summarize_news(news, symbols)

        (
            headline_column,
            news_symbol_column,
            news_start_column,
            news_end_column,
        ) = st.columns(4)

        headline_column.metric("Headlines", news_info["headline_count"])
        news_symbol_column.metric("Stocks covered", news_info["symbol_count"])
        news_start_column.metric(
            "First headline",
            news_info["first_date"].strftime("%Y-%m-%d"),
        )
        news_end_column.metric(
            "Last headline",
            news_info["last_date"].strftime("%Y-%m-%d"),
        )

        if news_info["symbols_without_news"]:
            st.warning(
                "No headlines for: "
                + ", ".join(news_info["symbols_without_news"])
                + ". These stocks will get a neutral sentiment score."
            )
        if news_info["symbols_without_prices"]:
            st.warning(
                "Headlines for symbols not in the price history will be "
                "ignored: " + ", ".join(news_info["symbols_without_prices"])
            )

        per_symbol = news_info["per_symbol"].copy()
        for column in ["First", "Last"]:
            per_symbol[column] = per_symbol[column].dt.strftime("%Y-%m-%d")

        news_table_column, news_preview_column = st.columns([1, 2])
        news_table_column.dataframe(
            per_symbol, hide_index=True, width="stretch"
        )

        news_preview = news.copy()
        news_preview["Date"] = news_preview["Date"].dt.strftime("%Y-%m-%d")
        news_preview_column.dataframe(
            news_preview, hide_index=True, width="stretch"
        )

st.divider()

st.header("Current Portfolio and Cash")

st.write(
    "Select the stocks you currently own and enter the number "
    "of shares held. Prices are taken from each stock's most "
    "recent row in the uploaded history."
)

portfolio_options = build_portfolio_options(history)

# The key includes the history-file signature. A new file therefore
# receives a fresh editor rather than reusing selections from the
# previous file.
editor_key = f"portfolio_editor_{history_signature[:12]}"
cash_key = f"cash_input_{history_signature[:12]}"

with st.form("current_portfolio_form"):
    edited_options = st.data_editor(
        portfolio_options,
        key=editor_key,
        width="stretch",
        hide_index=True,
        num_rows="fixed",
        disabled=[
            "Symbol",
            "Latest Price",
            "Price Date",
        ],
        column_config={
            "Include": st.column_config.CheckboxColumn(
                "Owned",
                help="Select this stock if it is in your current portfolio.",
                default=False,
            ),
            "Symbol": st.column_config.TextColumn(
                "Symbol",
                help="Symbols are taken from the uploaded history.",
            ),
            "Quantity": st.column_config.NumberColumn(
                "Shares Owned",
                help="Number of shares currently held.",
                min_value=0,
                step=1,
                format="%d",
            ),
            "Latest Price": st.column_config.NumberColumn(
                "Latest Price",
                help="Most recent closing price in the uploaded history.",
                min_value=0.0,
                format="$%.2f",
            ),
            "Price Date": st.column_config.TextColumn(
                "Price Date",
                help="Date associated with the displayed closing price.",
            ),
        },
    )

    available_cash = st.number_input(
        "Current cash balance",
        min_value=0.0,
        value=10_000.0,
        step=100.0,
        format="%.2f",
        key=cash_key,
        help=(
            "Cash that is currently available before any new "
            "trades are made."
        ),
    )

    portfolio_submitted = st.form_submit_button(
        "Save Current Portfolio",
        type="primary",
        width="stretch",
    )


if portfolio_submitted:
    try:
        current_portfolio = validate_current_portfolio(
            edited_options
        )
    except PortfolioInputError as error:
        st.error(str(error))
    else:
        st.session_state["current_portfolio"] = (
            current_portfolio
        )
        st.session_state["available_cash"] = float(
            available_cash
        )

        st.success(
            "The current portfolio and cash balance were saved."
        )
if "current_portfolio" in st.session_state:
    current_portfolio = st.session_state[
        "current_portfolio"
    ]
    saved_cash = st.session_state["available_cash"]

    st.subheader("Confirmed Starting State")

    if current_portfolio.empty:
        st.info(
            "No stocks are currently held. The starting portfolio "
            "contains cash only."
        )

        stock_value = 0.0
    else:
        display_portfolio = current_portfolio.copy()

        display_portfolio["Market Value"] = (
            display_portfolio["Quantity"]
            * display_portfolio["Price"]
        )

        stock_value = display_portfolio[
            "Market Value"
        ].sum()

        st.dataframe(
            display_portfolio,
            width="stretch",
            hide_index=True,
            column_config={
                "Price": st.column_config.NumberColumn(
                    "Latest Price",
                    format="$%.2f",
                ),
                "Market Value": st.column_config.NumberColumn(
                    "Market Value",
                    format="$%.2f",
                ),
            },
        )

    total_value = stock_value + saved_cash

    stock_value_column, cash_column, total_column = (
        st.columns(3)
    )

    stock_value_column.metric(
        "Stock Market Value",
        f"${stock_value:,.2f}",
    )

    cash_column.metric(
        "Available Cash",
        f"${saved_cash:,.2f}",
    )

    total_column.metric(
        "Total Starting Value",
        f"${total_value:,.2f}",
    )

    st.caption(
        "Market value is informational. The trade planner will "
        "use the share quantities, cash balance, latest prices, "
        "and trading fee when it constructs legal actions."
    )
else:
    st.warning(
        "Save the current portfolio before the trade-planning stage. "
        "The model stages below do not need it."
    )


# =====================================================================
# Sidebar: model settings
# =====================================================================

st.sidebar.header("Model settings")

horizon = st.sidebar.number_input(
    "Forward-return horizon (trading days)",
    min_value=1,
    max_value=120,
    value=20,
    step=1,
    help="The label is the return from today to this many days ahead.",
)

features = build_cached_features(history, int(horizon))
labeled = labeled_rows(features)

if labeled["Date"].nunique() < 3 * int(horizon) + 10:
    st.divider()
    st.error(
        "There is not enough history to build training, validation, and "
        "test sets with this horizon. Upload a longer history (a few years "
        "of daily data works well) or shorten the horizon."
    )
    st.stop()

default_train_end, default_validation_end = default_split_dates(labeled)
labeled_min = labeled["Date"].min().date()
labeled_max = labeled["Date"].max().date()

st.sidebar.subheader("Split dates")

train_end = st.sidebar.date_input(
    "Training ends",
    value=default_train_end.date(),
    min_value=labeled_min,
    max_value=labeled_max,
    key=f"train_end_{history_signature[:12]}_{horizon}",
)
validation_end = st.sidebar.date_input(
    "Validation ends",
    value=default_validation_end.date(),
    min_value=labeled_min,
    max_value=labeled_max,
    key=f"validation_end_{history_signature[:12]}_{horizon}",
)
embargo_days = st.sidebar.number_input(
    "Embargo (trading days)",
    min_value=0,
    max_value=250,
    value=int(horizon),
    step=1,
    help=(
        "Rows dropped at the end of the training and validation sets. "
        "Setting it equal to the horizon stops any label from seeing "
        "prices in the next set."
    ),
)

st.sidebar.subheader("Neural network")

hidden_text = st.sidebar.text_input(
    "Hidden layer sizes",
    value="64, 32",
    help="Comma-separated, one number per layer. '64, 32' = two layers.",
)
learning_rate = st.sidebar.number_input(
    "Learning rate",
    min_value=0.00001,
    max_value=1.0,
    value=0.001,
    step=0.0005,
    format="%.5f",
)
epochs = st.sidebar.number_input(
    "Epochs",
    min_value=1,
    max_value=1000,
    value=50,
    step=10,
)

with st.sidebar.expander("Advanced"):
    batch_size = st.number_input(
        "Batch size", min_value=8, max_value=4096, value=256, step=32
    )
    l2_penalty = st.number_input(
        "L2 penalty (alpha)",
        min_value=0.0,
        max_value=10.0,
        value=0.0001,
        step=0.0001,
        format="%.5f",
    )
    random_seed = st.number_input(
        "Random seed", min_value=0, value=42, step=1
    )


# =====================================================================
# Stage: features and labels
# =====================================================================

st.divider()
st.header("Features and Labels")

st.write(
    f"Each row is one stock on one day. Features use only data strictly before that "
    f"day. The label is the **continuous forward return** over the next "
    f"{int(horizon)} trading days: "
    f"`Close[t+{int(horizon)}] / Close[t] - 1`."
)

feature_rows_column, labeled_column, unlabeled_column = st.columns(3)
feature_rows_column.metric("Feature rows", f"{len(features):,}")
labeled_column.metric("Rows with a label", f"{len(labeled):,}")
unlabeled_column.metric(
    "Recent rows (no label yet)",
    f"{len(features) - len(labeled):,}",
    help="Too recent to know the forward return. Used for prediction.",
)

feature_preview = features.tail(200).copy()
feature_preview["Date"] = feature_preview["Date"].dt.strftime("%Y-%m-%d")
st.dataframe(
    feature_preview,
    hide_index=True,
    width="stretch",
    column_config={
        TARGET_COLUMN: st.column_config.NumberColumn(
            TARGET_COLUMN, format="%.4f"
        ),
    },
)

with st.expander("Label distribution"):
    label_stats = labeled[TARGET_COLUMN].describe().to_frame("Forward Return")
    st.dataframe(label_stats, width="stretch")
    st.caption(
        f"Share of rows with a positive forward return: "
        f"{(labeled[TARGET_COLUMN] > 0).mean():.1%}"
    )


# =====================================================================
# Stage: date split with embargo
# =====================================================================

st.divider()
st.header("Train / Validation / Test Split")

try:
    split = split_by_date(
        labeled,
        pd.Timestamp(train_end),
        pd.Timestamp(validation_end),
        int(embargo_days),
    )
except SplitError as error:
    st.error(str(error))
    st.stop()

st.dataframe(split.summary, hide_index=True, width="stretch")
st.caption(
    f"Embargo of {int(embargo_days)} trading days removed "
    f"{split.embargo_dropped:,} rows at the boundaries, so no training "
    f"label looks at prices from the validation or test period."
)


# =====================================================================
# Stage: normalization
# =====================================================================

st.header("Normalization")

scaler = FeatureScaler.fit(split.train)

st.write(
    "Features are z-scored using means and standard deviations computed "
    "from the **training set only**. The same numbers are then applied to "
    "validation and test."
)

stats_column, check_column = st.columns(2)

stats_column.dataframe(
    scaler.statistics_table(),
    hide_index=True,
    width="stretch",
    column_config={
        "Train Mean": st.column_config.NumberColumn(format="%.5f"),
        "Train Std": st.column_config.NumberColumn(format="%.5f"),
    },
)
check_column.dataframe(
    normalization_check(scaler, split),
    hide_index=True,
    width="stretch",
    column_config={
        "Mean of scaled features (avg)": st.column_config.NumberColumn(
            format="%.4f"
        ),
        "Std of scaled features (avg)": st.column_config.NumberColumn(
            format="%.4f"
        ),
    },
)
check_column.caption(
    "Training is exactly mean 0 / std 1. Validation and test differ "
    "slightly, which shows the scaler never saw them."
)


# =====================================================================
# Stage: neural network training
# =====================================================================

st.divider()
st.header("Neural Network")

try:
    hidden_layers = parse_hidden_layers(hidden_text)
except ModelSettingsError as error:
    st.error(str(error))
    st.stop()

training_settings = (
    history_signature,
    int(horizon),
    str(train_end),
    str(validation_end),
    int(embargo_days),
    hidden_layers,
    float(learning_rate),
    int(epochs),
    int(batch_size),
    float(l2_penalty),
    int(random_seed),
)

architecture = " → ".join(
    [str(len(FEATURE_COLUMNS))] + [str(size) for size in hidden_layers] + ["1"]
)
st.write(
    f"Architecture: **{architecture}** (inputs → hidden layers → predicted "
    f"return), ReLU activations, Adam optimizer, learning rate "
    f"{learning_rate:g}, {int(epochs)} epochs. Loss is mean squared error "
    f"in (percent return)²."
)

train_clicked = st.button(
    "Train neural network",
    type="primary",
    width="stretch",
)

if train_clicked:
    progress_bar = st.progress(0.0, text="Training...")
    live_chart = st.empty()
    live_rows = []

    def show_epoch(epoch: int, train_loss: float, validation_loss: float):
        live_rows.append(
            {
                "Epoch": epoch,
                "Train Loss": train_loss,
                "Validation Loss": validation_loss,
            }
        )
        progress_bar.progress(
            epoch / int(epochs),
            text=(
                f"Epoch {epoch}/{int(epochs)} — train {train_loss:.3f}, "
                f"validation {validation_loss:.3f}"
            ),
        )
        live_chart.altair_chart(
            loss_chart(pd.DataFrame(live_rows)),
            width="stretch",
        )

    result = train_network(
        scaler.transform(split.train),
        split.train[TARGET_COLUMN].to_numpy(),
        scaler.transform(split.validation),
        split.validation[TARGET_COLUMN].to_numpy(),
        hidden_layers=hidden_layers,
        learning_rate=float(learning_rate),
        epochs=int(epochs),
        batch_size=int(batch_size),
        l2_penalty=float(l2_penalty),
        random_state=int(random_seed),
        on_epoch=show_epoch,
    )

    progress_bar.empty()
    live_chart.empty()

    # Saved for the later stages (model comparison, ranking, ...).
    st.session_state["training_result"] = result
    st.session_state["training_settings"] = training_settings
    st.session_state["split"] = split
    st.session_state["scaler"] = scaler
    st.session_state["features"] = features


if "training_result" in st.session_state:
    result = st.session_state["training_result"]

    if st.session_state.get("training_settings") != training_settings:
        st.warning(
            "Settings have changed since this network was trained. "
            "Click **Train neural network** to retrain."
        )

    st.subheader("Training and validation loss")
    st.altair_chart(loss_chart(result.history), width="stretch")
    st.caption(
        "The y-axis is zoomed to the range of the losses, so the gap "
        "and the trend are easier to see. The lines do not start at zero."
    )

    best_row = result.history.loc[
        result.history["Epoch"] == result.best_epoch
    ].iloc[0]

    best_epoch_column, train_loss_column, validation_loss_column = (
        st.columns(3)
    )
    best_epoch_column.metric("Best epoch (lowest validation loss)", result.best_epoch)
    train_loss_column.metric("Train loss at best epoch", f"{best_row['Train Loss']:.3f}")
    validation_loss_column.metric(
        "Validation loss at best epoch",
        f"{best_row['Validation Loss']:.3f}",
    )
    st.caption(
        "The weights from the best epoch are kept. If validation loss "
        "rises while training loss keeps falling, the network is "
        "overfitting. Try fewer epochs, smaller layers, or more L2."
    )

    with st.expander("Loss per epoch"):
        st.dataframe(result.history, hide_index=True, width="stretch")

    st.subheader("Latest predictions")
    saved_scaler = st.session_state["scaler"]
    latest = latest_rows(st.session_state["features"])
    latest_predictions = latest[["Symbol", "Date", "Close"]].copy()
    latest_predictions["Predicted Return"] = result.predict(
        saved_scaler.transform(latest)
    )
    latest_predictions["Date"] = latest_predictions["Date"].dt.strftime("%Y-%m-%d")
    latest_predictions = latest_predictions.sort_values(
        "Predicted Return", ascending=False
    )
    st.session_state["latest_predictions"] = latest_predictions

    st.dataframe(
        latest_predictions,
        hide_index=True,
        width="stretch",
        column_config={
            "Close": st.column_config.NumberColumn(format="$%.2f"),
            "Predicted Return": st.column_config.NumberColumn(
                f"Predicted {int(horizon)}-day Return",
                format="percent",
            ),
        },
    )
    st.caption(
        "Expected return for each stock from its most recent day of data. "
        "These feed the sentiment and ranking stages next."
    )
else:
    st.info("Click **Train neural network** to train and see the loss curves.")



# ---------------------------------------------------------------------
# Model comparison and LLM sentiment
# ---------------------------------------------------------------------

import os
from model_comparison import compare_models
from sentiment import analyze_sentiment
from sentiment_model import compare_sentiment, predict_with_sentiment
if (
    "training_result" in st.session_state
    and st.session_state.get("training_settings")
    == training_settings
):
    llm_enabled = st.sidebar.checkbox(
        "Enable LLM", value=False
    )

    news_signature = (
        hashlib.sha256(
            uploaded_news.getvalue()
        ).hexdigest()
        if uploaded_news is not None else None
    )

    result_key = (
        training_settings,
        id(st.session_state["training_result"]),
        news_signature,
        llm_enabled
    )

    st.divider()
    st.header("Model Comparison")

    st.write(
        "Evaluate all models on the same held-out test set."
    )

    if llm_enabled:
        st.caption(
            "Live sentiment evaluation may use paid API requests."
        )

    if st.button("Compare models", width="stretch"):
        with st.spinner("Evaluating models..."):
            comparison = compare_models(
                st.session_state["split"],
                st.session_state["scaler"],
                st.session_state["training_result"],
                random_seed=int(random_seed)
            )

            try:
                extra, has_signal, sentiment_model_bundle = compare_sentiment(
                    st.session_state["split"],
                    st.session_state["scaler"],
                    st.session_state["training_result"],
                    st.session_state.get("news"),
                    llm_enabled,
                    random_seed=int(random_seed)
                )

                comparison = pd.concat(
                    [comparison, extra],
                    ignore_index=True
                )

                comparison["Difference from Baseline (pp)"] = (
                    (
                        comparison["Test Direction Accuracy"]
                        - comparison.iloc[0]["Test Direction Accuracy"]
                    ) * 100
                ).round(2)

                st.session_state["comparison_bundle"] = (
                    result_key, comparison, has_signal, sentiment_model_bundle
                )

            except ValueError as error:
                st.error(str(error))

    saved = st.session_state.get("comparison_bundle")

    if saved is not None and saved[0] == result_key:
        st.dataframe(
            saved[1],
            hide_index=True,
            width="stretch",
            column_config={
                "Test Direction Accuracy":
                    st.column_config.NumberColumn(
                        format="percent"
                    )
            }
        )

        if not saved[2]:
            st.info(
                "No varying sentiment signal was available "
                "in training. The seventh feature is neutral."
            )

        st.caption(
            "The zeroed-sentiment row tests the same "
            "seven-feature network with neutral sentiment."
        )

    st.divider()
    st.header("LLM Sentiment Analysis")

    st.write(
        "Scores range from -1 (negative) "
        "to +1 (positive)."
    )

    if not llm_enabled or not os.getenv("OPENAI_API_KEY"):
        st.info(
            "Offline mode: sentiment scores default to zero."
        )

    if st.button("Analyze sentiment", width="stretch"):
        with st.spinner("Analyzing headlines..."):
            sentiment_results = analyze_sentiment(
                st.session_state["latest_predictions"],
                st.session_state.get("news"),
                enabled=llm_enabled
            )

            st.session_state["sentiment_bundle"] = (
                result_key, sentiment_results
            )

    saved_sentiment = st.session_state.get(
        "sentiment_bundle"
    )

    if (
        saved_sentiment is not None
        and saved_sentiment[0] == result_key
    ):
        st.session_state["sentiment_results"] = (
            saved_sentiment[1]
        )

        st.dataframe(
            saved_sentiment[1],
            hide_index=True,
            width="stretch"
        )

        st.caption(
            "Only headlines published before the "
            "prediction date are used."
        )
    else:
        st.session_state.pop("sentiment_results", None)


# ---------------------------------------------------------------------
# Ranking and portfolio allocation
# ---------------------------------------------------------------------

from ranking import rank_and_allocate

if (
    "latest_predictions" in st.session_state
    and st.session_state.get("training_settings")
    == training_settings
):
    st.divider()
    st.header("Stock Ranking and Portfolio Allocation")

    top_n = st.sidebar.number_input(
        "Number of stocks to pick",
        min_value=1,
        max_value=len(st.session_state["latest_predictions"]),
        value=min(
            3, len(st.session_state["latest_predictions"])
        ),
        step=1
    )

    sentiment_weight = st.sidebar.slider(
        "Sentiment weight",
        min_value=0.0,
        max_value=0.10,
        value=0.02,
        step=0.005
    )

    trading_fee = st.sidebar.number_input(
        "Trading fee ($)",
        min_value=0.0,
        value=5.0,
        step=0.50
    )

    if "sentiment_results" not in st.session_state:
        st.info("Analyze sentiment before building the portfolio.")

    elif "current_portfolio" not in st.session_state:
        st.info("Save your current portfolio first.")

    else:
        try:
            predictions_for_ranking = (
                st.session_state["latest_predictions"].copy()
            )

            if (
                llm_enabled
                and saved is not None
                and saved[0] == result_key
                and len(saved) == 4
                and saved[2]
            ):
                enhanced = predict_with_sentiment(
                    latest_rows(st.session_state["features"]),
                    st.session_state["scaler"],
                    st.session_state["sentiment_results"],
                    saved[3]
                )

                predictions_for_ranking["Predicted Return"] = (
                    predictions_for_ranking["Symbol"].map(enhanced)
                )

                st.caption(
                    "Ranking uses the sentiment-enhanced neural network."
                )
            else:
                st.caption(
                    "Ranking uses the price-only neural network."
                )

            ranked, goal, summary = rank_and_allocate(
                predictions_for_ranking,
                st.session_state["sentiment_results"],
                st.session_state["current_portfolio"],
                st.session_state["available_cash"],
                trading_fee,
                top_n,
                sentiment_weight
            )

            st.session_state["ranked_stocks"] = ranked
            st.session_state["goal_portfolio"] = goal
            st.session_state["allocation_summary"] = summary

            st.write(
                "Final score = predicted return "
                "+ sentiment weight × sentiment score."
            )

            st.subheader("Full Stock Ranking")

            st.dataframe(
                ranked[[
                    "Rank",
                    "Symbol",
                    "Predicted Return",
                    "Sentiment Score",
                    "Final Score",
                    "Close",
                    "Reason"
                ]],
                hide_index=True,
                width="stretch",
                column_config={
                    "Predicted Return":
                        st.column_config.NumberColumn(
                            format="percent"
                        ),
                    "Final Score":
                        st.column_config.NumberColumn(
                            format="%.4f"
                        ),
                    "Close":
                        st.column_config.NumberColumn(
                            format="$%.2f"
                        )
                }
            )

            st.subheader("Goal Portfolio")

            st.dataframe(
                goal[[
                    "Symbol", "Close", "Shares", "Cost"
                ]],
                hide_index=True,
                width="stretch",
                column_config={
                    "Close":
                        st.column_config.NumberColumn(
                            format="$%.2f"
                        ),
                    "Cost":
                        st.column_config.NumberColumn(
                            format="$%.2f"
                        )
                }
            )

            c1, c2, c3, c4 = st.columns(4)

            c1.metric(
                "Starting Value",
                f"${summary['starting_value']:,.2f}"
            )

            c2.metric(
                "Goal Holdings",
                f"${summary['goal_value']:,.2f}"
            )

            c3.metric(
                "Estimated Fees",
                f"${summary['estimated_fees']:,.2f}"
            )

            c4.metric(
                "Estimated Cash Left",
                f"${summary['remaining_cash']:,.2f}"
            )

            st.caption(
                "Equal-dollar allocation with whole shares "
                "and a conservative trading-fee budget."
            )

        except ValueError as error:
            st.error(str(error))




# ---------------------------------------------------------------------
# Assignment 1 trade planner
# ---------------------------------------------------------------------

from trade_planner import plan_trades

if "ranked" in locals() and "goal" in locals():
    st.divider()
    st.header("Trade Planner")

    st.write(
        "Use A* search to reach the goal portfolio "
        "while minimizing trading fees."
    )

    st.caption(
        "Allowed trade sizes: 1, 10, and 100 shares. "
        "Cash must remain nonnegative."
    )

    current = st.session_state["current_portfolio"]
    cash = st.session_state["available_cash"]

    plan_key = (
        result_key,
        current.to_json(),
        goal.to_json(),
        ranked[["Symbol", "Close"]].to_json(),
        cash,
        trading_fee
    )

    if st.button(
        "Find optimal trade plan",
        type="primary",
        width="stretch"
    ):
        with st.spinner("Searching for legal trades..."):
            st.session_state.pop("trade_bundle", None)

            try:
                trades, final_cash, expanded = plan_trades(
                    current,
                    goal,
                    ranked,
                    cash,
                    trading_fee
                )

                st.session_state["trade_bundle"] = (
                    plan_key,
                    trades,
                    final_cash,
                    expanded
                )

            except ValueError as error:
                st.error(str(error))

    saved_plan = st.session_state.get("trade_bundle")

    if saved_plan is not None and saved_plan[0] == plan_key:
        _, trades, final_cash, expanded = saved_plan

        st.success(
            "A* search successfully reached the goal portfolio."
        )

        st.subheader("Optimal Trade Sequence")

        st.dataframe(
            trades,
            hide_index=True,
            width="stretch",
            column_config={
                "Price": st.column_config.NumberColumn(
                    format="$%.2f"
                ),
                "Fee": st.column_config.NumberColumn(
                    format="$%.2f"
                ),
                "Cash After": st.column_config.NumberColumn(
                    format="$%.2f"
                )
            }
        )

        total_fees = trades["Fee"].sum()

        c1, c2, c3, c4 = st.columns(4)

        c1.metric("Total Trades", len(trades))

        c2.metric(
            "Total Fees",
            f"${total_fees:,.2f}"
        )

        c3.metric(
            "Final Cash",
            f"${final_cash:,.2f}"
        )

        c4.metric("Expanded Nodes", expanded)

        st.subheader("Final Portfolio")

        st.dataframe(
            goal[["Symbol", "Shares", "Close"]],
            hide_index=True,
            width="stretch"
        )




# ---------------------------------------------------------------------
# Written explanation
# ---------------------------------------------------------------------

from explanation import build_explanation, generate_explanation

if (
    "saved_plan" in locals()
    and saved_plan is not None
    and saved_plan[0] == plan_key
):
    st.divider()
    st.header("Written Plan Explanation")

    offline_text, prompt = build_explanation(
        trades,
        goal,
        cash,
        final_cash
    )

    if st.button(
        "Generate explanation",
        width="stretch"
    ):
        with st.spinner("Generating explanation..."):
            explanation_text, explanation_mode = (
                generate_explanation(
                    prompt,
                    offline_text,
                    enabled=llm_enabled
                )
            )

            st.session_state["explanation_bundle"] = (
                plan_key,
                explanation_text,
                explanation_mode
            )

    saved_explanation = st.session_state.get(
        "explanation_bundle"
    )

    if (
        saved_explanation is not None
        and saved_explanation[0] == plan_key
    ):
        st.caption(saved_explanation[2])
        st.write(saved_explanation[1])

        with st.expander("View raw LLM prompt"):
            st.code(prompt, language="text")