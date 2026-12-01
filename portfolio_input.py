import pandas as pd


class PortfolioInputError(ValueError):
    """Raised when the current portfolio contains invalid values."""


def build_portfolio_options(
    history: pd.DataFrame,
) -> pd.DataFrame:
    """
    Build one portfolio-entry row for every stock in the history.

    The most recent closing price available for each individual stock
    is used. Stocks do not need to share exactly the same final date.
    """
    latest_rows = (
        history
        .sort_values(["Symbol", "Date"])
        .groupby("Symbol", sort=True)
        .tail(1)
        .sort_values("Symbol")
        .reset_index(drop=True)
    )

    options = latest_rows[
        ["Symbol", "Close", "Date"]
    ].copy()

    options = options.rename(
        columns={
            "Close": "Latest Price",
            "Date": "Price Date",
        }
    )

    options["Price Date"] = (
        options["Price Date"].dt.strftime("%Y-%m-%d")
    )

    # Place the editable columns first.
    options.insert(0, "Include", False)
    options.insert(2, "Quantity", 0)

    return options[
        [
            "Include",
            "Symbol",
            "Quantity",
            "Latest Price",
            "Price Date",
        ]
    ]


def validate_current_portfolio(
    edited_options: pd.DataFrame,
) -> pd.DataFrame:
    """
    Validate the user's holdings and return a clean planner-ready table.

    The result contains:
        Symbol, Quantity, Price, Price Date

    Stocks with a zero quantity are omitted.
    """
    portfolio = edited_options.copy()

    portfolio["Quantity"] = pd.to_numeric(
        portfolio["Quantity"],
        errors="coerce",
    )

    invalid_quantities = (
        portfolio["Quantity"].isna()
        | portfolio["Quantity"].lt(0)
        | portfolio["Quantity"].mod(1).ne(0)
    )

    if invalid_quantities.any():
        invalid_symbols = portfolio.loc[
            invalid_quantities,
            "Symbol",
        ].tolist()

        raise PortfolioInputError(
            "Share quantities must be nonnegative whole numbers. "
            f"Check: {', '.join(invalid_symbols)}."
        )

    portfolio["Quantity"] = portfolio["Quantity"].astype("int64")

    # A stock is part of the current portfolio only when it is
    # selected and its quantity is greater than zero.
    portfolio = portfolio.loc[
        portfolio["Include"]
        & portfolio["Quantity"].gt(0)
    ].copy()

    portfolio = portfolio.rename(
        columns={"Latest Price": "Price"}
    )

    return portfolio[
        ["Symbol", "Quantity", "Price", "Price Date"]
    ].reset_index(drop=True)
