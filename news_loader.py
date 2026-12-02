import io

import pandas as pd

from data_loader import normalize_column_name, describe_invalid_rows


class NewsSourceError(ValueError):
    """Raised when an uploaded news/headline file is invalid."""


NEWS_COLUMN_ALIASES = {
    "Date": ["date", "publisheddate", "published", "datetime"],
    "Symbol": ["symbol", "ticker"],
    "Headline": ["headline", "title", "text", "news"],
}


def _find_news_columns(dataframe: pd.DataFrame) -> dict[str, str]:
    """Match uploaded column names to Date, Symbol, and Headline."""
    normalized_columns = {
        normalize_column_name(column): column
        for column in dataframe.columns
    }

    rename_map = {}
    missing_columns = []

    for required_name, aliases in NEWS_COLUMN_ALIASES.items():
        original_name = next(
            (
                normalized_columns[normalize_column_name(alias)]
                for alias in aliases
                if normalize_column_name(alias) in normalized_columns
            ),
            None,
        )

        if original_name is None:
            missing_columns.append(required_name)
        else:
            rename_map[original_name] = required_name

    if missing_columns:
        raise NewsSourceError(
            "The news CSV is missing required columns: "
            + ", ".join(missing_columns)
            + "."
        )

    return rename_map


def load_news(file_bytes: bytes) -> pd.DataFrame:
    """
    Load, validate, and clean a headline CSV.

    Required columns (case/spacing insensitive):
        Date      - YYYY-MM-DD (a time part is allowed and dropped)
        Symbol    - ticker the headline is about
        Headline  - the headline text

    Any extra columns (for example Source) are kept.

    Returns a DataFrame sorted by Date then Symbol.
    """
    try:
        dataframe = pd.read_csv(io.BytesIO(file_bytes))
    except pd.errors.EmptyDataError as error:
        raise NewsSourceError("The uploaded news CSV is empty.") from error
    except pd.errors.ParserError as error:
        raise NewsSourceError(
            "The uploaded news file could not be parsed as CSV."
        ) from error

    if dataframe.empty:
        raise NewsSourceError(
            "The news CSV contains headings but no data rows."
        )

    rename_map = _find_news_columns(dataframe)
    dataframe = dataframe.rename(columns=rename_map).copy()

    dataframe["Symbol"] = (
        dataframe["Symbol"].fillna("").astype(str).str.strip().str.upper()
    )
    dataframe["Headline"] = (
        dataframe["Headline"].fillna("").astype(str).str.strip()
    )
    dataframe["Date"] = pd.to_datetime(
        dataframe["Date"], errors="coerce"
    ).dt.normalize()

    invalid_dates = dataframe["Date"].isna()
    invalid_symbols = dataframe["Symbol"].eq("")
    invalid_headlines = dataframe["Headline"].eq("")

    validation_errors = []

    if invalid_dates.any():
        validation_errors.append(
            "invalid dates on CSV rows " + describe_invalid_rows(invalid_dates)
        )
    if invalid_symbols.any():
        validation_errors.append(
            "missing symbols on CSV rows "
            + describe_invalid_rows(invalid_symbols)
        )
    if invalid_headlines.any():
        validation_errors.append(
            "empty headlines on CSV rows "
            + describe_invalid_rows(invalid_headlines)
        )

    if validation_errors:
        raise NewsSourceError("; ".join(validation_errors) + ".")

    # Exact duplicate headlines add nothing for the LLM.
    dataframe = dataframe.drop_duplicates(
        subset=["Date", "Symbol", "Headline"]
    )

    ordered = ["Date", "Symbol", "Headline"]
    extras = [column for column in dataframe.columns if column not in ordered]

    return (
        dataframe[ordered + extras]
        .sort_values(["Date", "Symbol"])
        .reset_index(drop=True)
    )


def summarize_news(news: pd.DataFrame, price_symbols: list[str]) -> dict:
    """Basic information about the news source for display."""
    news_symbols = set(news["Symbol"].unique())
    price_symbol_set = set(price_symbols)

    per_symbol = (
        news.groupby("Symbol")
        .agg(
            Headlines=("Headline", "size"),
            First=("Date", "min"),
            Last=("Date", "max"),
        )
        .reset_index()
    )

    return {
        "headline_count": len(news),
        "symbol_count": len(news_symbols),
        "first_date": news["Date"].min(),
        "last_date": news["Date"].max(),
        "per_symbol": per_symbol,
        "symbols_without_prices": sorted(news_symbols - price_symbol_set),
        "symbols_without_news": sorted(price_symbol_set - news_symbols),
    }