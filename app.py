import pandas as pd
import streamlit as st

from data_loader import StockHistoryError, load_stock_history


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


try:
    history = load_cached_history(uploaded_file.getvalue())
except StockHistoryError as error:
    st.error(f"Stock-history validation failed: {error}")
    st.stop()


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
