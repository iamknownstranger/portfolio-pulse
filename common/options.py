"""Pure option-chain processing, Black-Scholes and Black-76 math.

Extracted from the Option Chain page so the logic can be unit tested
without importing Streamlit.
"""

from datetime import datetime, timedelta
from math import erf, exp, isfinite, log, log1p, pi, sqrt

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import ndtr
from scipy.stats import norm

RISK_FREE_RATE = 0.07


def calculate_greeks(S, K, T, r, iv, option_type="call"):
    """Option Greeks (Delta, Gamma, Theta, Vega) via Black-Scholes."""
    if T <= 0 or iv <= 0 or S <= 0:
        return {"Delta": 0, "Gamma": 0, "Theta": 0, "Vega": 0}
    try:
        d1 = (np.log(S / K) + (r + 0.5 * iv ** 2) * T) / (iv * np.sqrt(T))
        d2 = d1 - iv * np.sqrt(T)
        pdf_d1 = norm.pdf(d1)

        vega = S * pdf_d1 * np.sqrt(T) / 100
        gamma = pdf_d1 / (S * iv * np.sqrt(T))

        if option_type == "call":
            delta = norm.cdf(d1)
            theta = (- (S * pdf_d1 * iv) / (2 * np.sqrt(T)) - r * K * np.exp(-r * T) * norm.cdf(d2)) / 365
        else:  # put
            delta = norm.cdf(d1) - 1
            theta = (- (S * pdf_d1 * iv) / (2 * np.sqrt(T)) + r * K * np.exp(-r * T) * norm.cdf(-d2)) / 365
    except (ValueError, ZeroDivisionError):
        return {"Delta": 0, "Gamma": 0, "Theta": 0, "Vega": 0}

    return {"Delta": delta, "Gamma": gamma, "Theta": theta, "Vega": vega}



def _option_sign(option_type):
    if option_type == "call":
        return 1
    if option_type == "put":
        return -1
    raise ValueError("option_type must be 'call' or 'put'.")


def _forward_log_moneyness(F, K):
    if F / 2 <= K <= 2 * F:
        return log1p((F - K) / K)
    return log(F) - log(K)


def _black76_time_value(F, K, total_vol, log_moneyness):
    """Undiscounted time value from the out-of-the-money leg of parity."""
    if total_vol == 0:
        return 0.0
    if F == K:
        return F * erf(total_vol / (2 * sqrt(2)))
    d1 = log_moneyness / total_vol + total_vol / 2
    d2 = log_moneyness / total_vol - total_vol / 2
    if F < K:
        return max(0.0, F * float(ndtr(d1)) - K * float(ndtr(d2)))
    return max(0.0, K * float(ndtr(-d2)) - F * float(ndtr(-d1)))


def calculate_black76_price_and_greeks(F, K, T, r, iv, option_type="call"):
    """European futures option price and Greeks, per quote unit.

    F is the futures price, T is in years, and r and iv are decimals.
    Delta and Gamma differentiate with respect to F. Theta is the price
    change per year of elapsed time holding F fixed, and Vega is per unit
    change in decimal volatility. For expired or deterministic inputs the
    model uses intrinsic value (discounted until expiry), with midpoint
    Delta at the strike and zero Gamma and Vega at the boundary.
    """
    sign = _option_sign(option_type)
    F, K, T, r, iv = map(float, (F, K, T, r, iv))
    if not all(map(isfinite, (F, K, T, r, iv))):
        raise ValueError("Black-76 inputs must be finite.")
    try:
        discount = exp(-r * max(0.0, T))
    except OverflowError as exc:
        raise ValueError("Black-76 discount factor exceeds the supported numeric range.") from exc
    if not isfinite(discount) or discount == 0:
        raise ValueError("Black-76 discount factor exceeds the supported numeric range.")

    moneyness = sign * (F - K)
    intrinsic = max(moneyness, 0.0)
    root_time = sqrt(max(T, 0.0))
    total_vol = iv * root_time
    if T <= 0 or total_vol <= 0 or F <= 0 or K <= 0:
        price = discount * intrinsic
        itm_weight = 1.0 if moneyness > 0 else 0.0
        if moneyness == 0:
            itm_weight = 0.5
        values = {
            "Price": price, "Delta": discount * sign * itm_weight, "Gamma": 0.0,
            "Theta": r * price if T > 0 else 0.0, "Vega": 0.0,
        }
    else:
        log_moneyness = _forward_log_moneyness(F, K)
        d1 = log_moneyness / total_vol + total_vol / 2
        discounted_density = discount * exp(-0.5 * d1 * d1) / sqrt(2 * pi)
        price = discount * (intrinsic + _black76_time_value(F, K, total_vol, log_moneyness))
        first_vega = F * discounted_density
        values = {
            "Price": price,
            "Delta": discount * sign * float(ndtr(sign * d1)),
            "Gamma": discounted_density / F / total_vol,
            "Theta": r * price - first_vega * (iv / 2) / root_time,
            "Vega": first_vega * root_time,
        }
    if not all(map(isfinite, values.values())):
        raise ValueError("Black-76 price or Greeks exceed the supported numeric range.")
    return values


def implied_volatility_black76(market_price, F, K, T, r, option_type="call"):
    """Recover annual decimal volatility, or None when no root is available.

    A price exactly at discounted intrinsic has zero implied volatility.
    Expired or nonpositive underlyings/strikes have no identifiable volatility.
    """
    sign = _option_sign(option_type)
    market_price, F, K, T, r = map(float, (market_price, F, K, T, r))
    if not all(map(isfinite, (market_price, F, K, T, r))) or min(F, K, T) <= 0:
        return None
    try:
        discount = exp(-r * T)
    except OverflowError:
        return None
    intrinsic = discount * max(sign * (F - K), 0.0)
    upper_price = discount * (F if sign == 1 else K)
    if not isfinite(upper_price) or not intrinsic <= market_price < upper_price:
        return None
    if market_price == intrinsic:
        return 0.0

    log_moneyness = _forward_log_moneyness(F, K)
    time_value = market_price - intrinsic

    def premium_error(total_vol):
        return discount * _black76_time_value(F, K, total_vol, log_moneyness) - time_value

    # Brent's bracket is in total standard deviations, independent of expiry.
    upper = 16 + sqrt(2 * abs(log_moneyness))
    try:
        total_vol = brentq(premium_error, 0.0, upper, xtol=1e-14)
    except (ValueError, RuntimeError):
        return None
    iv = total_vol / sqrt(T)
    return iv if isfinite(iv) else None


def calculate_max_pain(df):
    """Settlement strike minimizing aggregate intrinsic payout to option holders."""
    if "CE_OI" not in df.columns or "PE_OI" not in df.columns:
        return 0
    strikes = df.index.values
    ce_oi = df["CE_OI"].values
    pe_oi = df["PE_OI"].values
    total_loss = [
        np.sum(np.maximum(s - strikes, 0) * ce_oi) + np.sum(np.maximum(strikes - s, 0) * pe_oi)
        for s in strikes
    ]
    if not total_loss:
        return 0
    return strikes[np.argmin(total_loss)]


def build_final_df(options_list, expiry_date):
    """Combine per-option records into a strike-indexed CE_/PE_ DataFrame."""
    if not options_list:
        return pd.DataFrame()
    df = pd.DataFrame(options_list)
    # Drop Type after splitting: the CE_/PE_ prefixes carry it, and keeping a
    # string column breaks numeric formatting of the combined frame.
    df_calls = df[df["Type"] == "CE"].drop(columns="Type").set_index("Strike").add_prefix("CE_")
    df_puts = df[df["Type"] == "PE"].drop(columns="Type").set_index("Strike").add_prefix("PE_")
    full_df = pd.concat([df_calls, df_puts], axis=1).sort_index()
    full_df.columns.name = expiry_date
    return full_df.fillna(0)


def process_nse_data(data, selected_expiry, current_price):
    """Build an option-chain DataFrame from the NSE JSON format."""
    options = []
    records = data.get("records", {}).get("data", [])
    expiry_dt = datetime.strptime(selected_expiry, "%d-%b-%Y")
    time_to_expiry = (expiry_dt - datetime.now() + timedelta(hours=8)).days / 365.0

    for record in records:
        # Legacy NSE rows carry "expiryDate"; the option-chain-v3 API uses
        # "expiryDates" (same '%d-%b-%Y' format, one expiry per response).
        record_expiry = record.get("expiryDate", record.get("expiryDates"))
        if record_expiry != selected_expiry:
            continue
        for opt_type in ["CE", "PE"]:
            option_data = record.get(opt_type, {})
            if not option_data or "strikePrice" not in option_data:
                continue

            iv = option_data.get("impliedVolatility", 0) / 100
            greeks = calculate_greeks(
                current_price, option_data["strikePrice"], time_to_expiry,
                RISK_FREE_RATE, iv, "call" if opt_type == "CE" else "put",
            )

            options.append({
                "Type": opt_type, "Strike": option_data["strikePrice"],
                "LTP": option_data.get("lastPrice", 0),
                "IV": iv * 100, "OI": option_data.get("openInterest", 0),
                "Chg_OI": option_data.get("changeinOpenInterest", 0),
                "Volume": option_data.get("totalTradedVolume", 0), **greeks,
            })
    return build_final_df(options, selected_expiry)


def process_yfinance_data(data, selected_expiry, current_price):
    """Build an option-chain DataFrame from the yfinance option_chain format."""
    options = []
    expiry_dt = datetime.strptime(selected_expiry, "%Y-%m-%d")
    time_to_expiry = (expiry_dt - datetime.now() + timedelta(hours=8)).days / 365.0

    for df_type, opt_type in [(data.calls, "CE"), (data.puts, "PE")]:
        for _, row in df_type.iterrows():
            iv = row.get("impliedVolatility", 0)
            greeks = calculate_greeks(
                current_price, row["strike"], time_to_expiry,
                RISK_FREE_RATE, iv, "call" if opt_type == "CE" else "put",
            )

            options.append({
                "Type": opt_type, "Strike": row["strike"],
                "LTP": row.get("lastPrice", 0),
                "IV": iv * 100, "OI": row.get("openInterest", 0),
                "Chg_OI": 0,  # yfinance doesn't provide change in OI
                "Volume": row.get("volume", 0), **greeks,
            })
    return build_final_df(options, selected_expiry)
