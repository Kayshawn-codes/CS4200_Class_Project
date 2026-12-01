import io

import pandas as pd


class StockHistoryError(ValueError):
    """Raised when an uploaded stock-history file is invalid."""


COLUMN_ALIASES = {
    "Date": ["date"],
    "Symbol": ["symbol", "ticker"],
    "Close": ["close", "closingprice", "adjclose", "adjustedclose"],
    "Volume": ["volume"],
}


def normalize_column_name(name: str) -> str:
    """
    Convert a column name to a form that is easy to compare.

    Examples:
        "Adj Close" -> "adjclose"
        " closing_price " -> "closingprice"
    """
    return "".join(character for character in name.lower() if character.isalnum())


def find_required_columns(dataframe: pd.DataFrame) -> dict[str, str]:
    """
    Match the uploaded columns to the four required canonical columns.

    Returns a mapping such as:
        {
            "date": "Date",
            "ticker": "Symbol",
            "adj_close": "Close",
            "volume": "Volume",
        }
    """
    normalized_columns = {
        normalize_column_name(column): column
        for column in dataframe.columns
    }

    rename_map = {}
    missing_columns = []

    for required_name, aliases in COLUMN_ALIASES.items():
        original_name = None

        for alias in aliases:
            normalized_alias = normalize_column_name(alias)

            if normalized_alias in normalized_columns:
                original_name = normalized_columns[normalized_alias]
                break

        if original_name is None:
            missing_columns.append(required_name)
        else:
            rename_map[original_name] = required_name

    if missing_columns:
        missing_text = ", ".join(missing_columns)

        raise StockHistoryError(
            f"The CSV is missing required columns: {missing_text}."
        )

    return rename_map


def describe_invalid_rows(mask: pd.Series, limit: int = 5) -> str:
    """
    Convert invalid DataFrame indices into human-readable CSV row numbers.

    We add 2 because:
      - DataFrame indexing starts at zero.
      - CSV row 1 contains the column headings.
    """
    csv_rows = (mask[mask].index + 2).tolist()
    displayed_rows = csv_rows[:limit]

    result = ", ".join(str(row) for row in displayed_rows)

    if len(csv_rows) > limit:
        result += ", ..."

    return result


def load_stock_history(file_bytes: bytes) -> pd.DataFrame:
    """
    Load, validate, and clean a stock-history CSV.

    Parameters
    ----------
    file_bytes:
        Raw bytes obtained from Streamlit's uploaded file.

    Returns
    -------
    pandas.DataFrame
        A sorted DataFrame with Date, Symbol, Close, and Volume columns.
    """
    try:
        dataframe = pd.read_csv(io.BytesIO(file_bytes))
    except pd.errors.EmptyDataError as error:
        raise StockHistoryError("The uploaded CSV is empty.") from error
    except pd.errors.ParserError as error:
        raise StockHistoryError(
            "The uploaded file could not be parsed as CSV."
        ) from error

    if dataframe.empty:
        raise StockHistoryError("The CSV contains headings but no data rows.")

    rename_map = find_required_columns(dataframe)

    dataframe = (
        dataframe[list(rename_map.keys())]
        .rename(columns=rename_map)
        .copy()
    )

    # Clean the symbol text before validating it.
    dataframe["Symbol"] = (
        dataframe["Symbol"]
        .fillna("")
        .astype(str)
        .str.strip()
        .str.upper()
    )

    # Invalid values become NaN or NaT so we can identify them.
    dataframe["Date"] = pd.to_datetime(
        dataframe["Date"],
        format="%Y-%m-%d",
        errors="coerce",
    )

    dataframe["Close"] = pd.to_numeric(
        dataframe["Close"],
        errors="coerce",
    )

    dataframe["Volume"] = pd.to_numeric(
        dataframe["Volume"],
        errors="coerce",
    )

    invalid_dates = dataframe["Date"].isna()
    invalid_symbols = dataframe["Symbol"].eq("")
    invalid_prices = (
        dataframe["Close"].isna()
        | dataframe["Close"].le(0)
    )
    invalid_volumes = (
        dataframe["Volume"].isna()
        | dataframe["Volume"].lt(0)
        | dataframe["Volume"].mod(1).ne(0)
    )

    validation_errors = []

    if invalid_dates.any():
        validation_errors.append(
            "invalid dates on CSV rows "
            + describe_invalid_rows(invalid_dates)
        )

    if invalid_symbols.any():
        validation_errors.append(
            "missing symbols on CSV rows "
            + describe_invalid_rows(invalid_symbols)
        )

    if invalid_prices.any():
        validation_errors.append(
            "invalid closing prices on CSV rows "
            + describe_invalid_rows(invalid_prices)
        )

    if invalid_volumes.any():
        validation_errors.append(
            "invalid volumes on CSV rows "
            + describe_invalid_rows(invalid_volumes)
        )

    if validation_errors:
        raise StockHistoryError("; ".join(validation_errors) + ".")

    # One stock should have at most one row for any trading date.
    duplicate_rows = dataframe.duplicated(
        subset=["Date", "Symbol"],
        keep=False,
    )

    if duplicate_rows.any():
        duplicate_examples = (
            dataframe.loc[duplicate_rows, ["Date", "Symbol"]]
            .head(5)
            .copy()
        )

        duplicate_examples["Date"] = (
            duplicate_examples["Date"].dt.strftime("%Y-%m-%d")
        )

        examples = ", ".join(
            f"{row.Symbol} on {row.Date}"
            for row in duplicate_examples.itertuples()
        )

        raise StockHistoryError(
            "Each stock may have only one row per date. "
            f"Duplicate examples: {examples}."
        )

    dataframe["Volume"] = dataframe["Volume"].astype("int64")

    dataframe = (
        dataframe.sort_values(["Date", "Symbol"])
        .reset_index(drop=True)
    )

    return dataframe
