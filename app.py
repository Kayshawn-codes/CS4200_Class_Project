import hashlib

import pandas as pd
import streamlit as st

from data_loader import StockHistoryError, load_stock_history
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


uploaded_file = st.file_uploader(
    "Upload stock price history",
    type=["csv"],
    help=(
        "The CSV must contain Date, Symbol, Close, and Volume columns. "
        "Dates must use YYYY-MM-DD."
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
    use_container_width=True,
    hide_index=True,
)

with st.expander("Validation summary"):
    st.write("Required columns were found.")
    st.write("All dates use the expected format.")
    st.write("All closing prices are greater than zero.")
    st.write("All volumes are nonnegative whole numbers.")
    st.write("No duplicate stock/date pairs were found.")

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
        use_container_width=True,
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
        "Save the current portfolio before continuing to the "
        "prediction pipeline."
    )
