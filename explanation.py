import json
import os
import urllib.request


def build_explanation(trades, goal, starting_cash, final_cash):
    total_fees = trades["Fee"].sum()

    holdings = ", ".join(
        f"{int(row.Shares)} shares of {row.Symbol}"
        for row in goal.itertuples(index=False)
        if row.Shares > 0
    ) or "no stocks"

    actions = trades.groupby(
        ["Action", "Symbol"]
    )["Quantity"].sum()

    trade_summary = ", ".join(
        f"{action} {quantity} shares of {symbol}"
        for (action, symbol), quantity in actions.items()
    ) or "No trades required"

    offline_text = (
        f"The plan targets {holdings}, selected using the "
        f"stock ranking results. The required actions are: "
        f"{trade_summary}. The plan starts with "
        f"${starting_cash:,.2f} in cash and requires "
        f"{len(trades)} trades with total fees of "
        f"${total_fees:,.2f}. After completing the trades, "
        f"${final_cash:,.2f} remains in cash."
    )

    prompt = (
        "Explain this completed classroom stock trade plan "
        "in one short, readable paragraph. "
        "Use only the supplied facts. Do not invent numbers, "
        "calculate new values, or guarantee future returns.\n\n"
        f"Starting cash: ${starting_cash:,.2f}\n"
        f"Goal holdings: {holdings}\n"
        f"Trade actions: {trade_summary}\n"
        f"Number of trades: {len(trades)}\n"
        f"Total fees: ${total_fees:,.2f}\n"
        f"Final cash: ${final_cash:,.2f}\n"
    )

    return offline_text, prompt


def generate_explanation(prompt, fallback, enabled=False):
    api_key = os.getenv("OPENAI_API_KEY", "").strip()

    if not enabled or not api_key:
        return fallback, "Offline template"

    payload = {
        "model": os.getenv("OPENAI_MODEL", "gpt-5-mini"),
        "messages": [
            {
                "role": "system",
                "content": "Explain supplied trade plans accurately."
            },
            {
                "role": "user",
                "content": prompt
            }
        ]
    }

    request = urllib.request.Request(
        "https://api.openai.com/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json"
        },
        method="POST"
    )

    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            result = json.loads(response.read())

        explanation = result["choices"][0]["message"]["content"]

        if not explanation or not explanation.strip():
            return fallback, "Offline fallback"

        return explanation.strip(), "LLM generated"

    except Exception:
        return fallback, "Offline fallback"