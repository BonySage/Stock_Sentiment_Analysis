'''
Streamlit dashboard:  streamlit run app.py

Dark "cockpit" layout (theme in .streamlit/config.toml):

  Sidebar       - pick a stock, see each one's last move, and the data status.
                  In live mode (data.DATA_END = None) it also has an "Update now"
                  button that runs live_pipeline/automation.py's jobs.
  Cards         - last close, recent news mood, and how strongly mood and price
                  move together, before and after removing the sector's move.
  Overview      - % change over the chosen range, then each day's move (bars)
                  with the news mood (dots). Click a day to explain it.
  Headlines     - the actual articles behind any day.
  Evidence      - for proving. Correlations always use the stock's whole history,
                  no matter which range is being explored, so no statistic is ever
                  computed from 5 bars.
  Learn         - the companies and a glossary of every term on the page.
'''

import os
from functools import partial

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

import analysis
import data

# The finished project only reads sentiment_stock.db, so no API key or internet
# is needed. Live mode also loads live_pipeline/, which downloads new prices and
# news (see live_pipeline/README.md).
LIVE = data.DATA_END is None
if LIVE:
    from live_pipeline import automation

UP_COLOR = "#3DDC97"
DOWN_COLOR = "#FF8A5B"
LINE_COLOR = "#8DB8FF"
MOOD_DOT_COLOR = "#E8EAF0"
MOOD_UP_COLOR = "#8DB8FF"      # news more upbeat than usual
MOOD_DOWN_COLOR = "#5E6B8A"    # gloomier than usual (darker, so it differs in lightness too)
MUTED_COLOR = "#9097A6"
RULE_COLOR = "#5A6273"
FAINT_COLOR = "#3A4050"
SELECTED_BG = "#1E222B"
PAGE_BG = "#0F1115"

RANGES = ["1W", "1M", "3M"]   # YTD dropped: the data only covers Jan to Oct 5
RANGE_NAMES = {"1W": "1 week", "1M": "1 month", "3M": "3 months"}
MOOD_SOURCES = {"Alpha Vantage": "av", "FinBERT": "fb"}

STOCKS = {
    "AAPL": {
        "name": "Apple",
        "sector": "Technology · consumer electronics",
        "about": "Makes the iPhone, Mac, iPad and Apple Watch, and sells services like the "
                 "App Store, iCloud and Apple Music. One of the largest companies in the world, "
                 "so its stock usually moves calmly compared with smaller chip makers.",
    },
    "MU": {
        "name": "Micron Technology",
        "sector": "Semiconductors · memory chips",
        "about": "Makes memory chips (DRAM and NAND) used in phones, PCs and AI data centers. "
                 "Memory prices rise and fall in cycles, so Micron's stock can swing hard on "
                 "news about chip demand.",
    },
    "NVDA": {
        "name": "NVIDIA",
        "sector": "Semiconductors · AI and graphics chips",
        "about": "Designs GPUs, the chips that power video games and most of today's AI "
                 "training. It is one of the most talked-about stocks, so it gets a lot of news.",
    },
}

# Alpha Vantage's own sentiment cutoffs, from most negative to most positive
MOOD_ZONES = [
    (-1.00, -0.35, "Bearish", "▼▼ Bearish"),
    (-0.35, -0.15, "Somewhat bearish", "▼ Somewhat bearish"),
    (-0.15, 0.15, "Neutral", "● Neutral"),
    (0.15, 0.35, "Somewhat bullish", "▲ Somewhat bullish"),
    (0.35, 1.00, "Bullish", "▲▲ Bullish"),
]

st.set_page_config(page_title="News Mood vs. Stock Moves", page_icon="📰", layout="wide")

# Small touches the theme can't do: the selected stock in the sidebar is a dark,
# outlined button (not a solid blue one, which made the green/orange % hard to read)
st.html("""<style>
section[data-testid="stSidebar"] button[data-testid="stBaseButton-primary"] {
    background: #262B36; border: 1px solid #8DB8FF; color: #E8EAF0;
}
section[data-testid="stSidebar"] button[data-testid="stBaseButton-primary"]:hover {
    background: #2D3340; border-color: #B9D3FF; color: #FFFFFF;
}
</style>""")


# ---------------- cached data access ----------------

@st.cache_data(ttl=3600)
def get_buckets(ticker, bucket, min_relevance, exclude_filings):
    with data.connect() as conn:
        return data.get_buckets(conn, ticker, bucket=bucket,
                                min_relevance=min_relevance, exclude_filings=exclude_filings)


@st.cache_data(ttl=3600)
def get_headlines(ticker, first, last, min_relevance, exclude_filings):
    with data.connect() as conn:
        return data.headlines(conn, ticker, first, last, min_relevance, exclude_filings)


@st.cache_data(ttl=3600)
def get_sessions(ticker, min_relevance, exclude_filings):
    with data.connect() as conn:
        return analysis.load_sessions(conn, ticker, min_relevance, exclude_filings)


@st.cache_data(ttl=3600)
def get_stats(sessions, mood_column, return_col):
    renamed = sessions.copy()
    renamed["alpha_vantage"] = sessions[mood_column]     # summarize() reads this column
    return (analysis.summarize(renamed, return_col),
            analysis.lag_profile(sessions, mood_column, return_col))


def stock_stats(ticker, min_relevance, exclude_filings, mood_column):
    '''Whole-history statistics for one stock, against its own move and against its sector.

    Returns None when there are too few trading days to trust a correlation.
    '''
    sessions = get_sessions(ticker, min_relevance, exclude_filings)
    if len(sessions) < analysis.MIN_DAYS:
        return None
    own = get_stats(sessions, mood_column, "return_pct")[0]
    sector = None
    if "excess_return_pct" in sessions and sessions["excess_return_pct"].notna().sum() >= analysis.MIN_DAYS:
        sector = get_stats(sessions, mood_column, "excess_return_pct")[0]
    return {"own": own, "sector": sector}


# ---------------- live mode only ----------------

AUTO_PRICE_HOURS = 6     # when the dashboard opens, refresh prices at most this often


@st.cache_resource
def auto_update_state():
    # One per server, shared by every visitor, so prices aren't re-downloaded on every page load
    return {"last_run": None}


def latest_price_date():
    with data.connect() as conn:
        if not data.has_prices_table(conn):
            return None
        return conn.execute("SELECT MAX(date) FROM prices").fetchone()[0]


def auto_update_prices():
    state = auto_update_state()
    now = pd.Timestamp.now(tz="UTC")
    if state["last_run"] is not None and now - state["last_run"] < pd.Timedelta(hours=AUTO_PRICE_HOURS):
        return
    state["last_run"] = now
    before = latest_price_date()
    with st.spinner("Checking yfinance for new closing prices..."):
        try:
            with data.connect() as conn:
                automation.update_prices(conn, log=lambda _: None)
        except Exception:
            return      # offline: keep showing the stored prices
    if latest_price_date() != before:
        st.cache_data.clear()


def run_update():
    '''Run both automation jobs from the sidebar button, showing progress, then reload.'''
    with st.status("Updating data...", expanded=True) as status:
        with data.connect() as conn:
            status.write("**Prices** (yfinance)")
            price_result, price_message = automation.update_prices(conn, log=status.write)
            auto_update_state()["last_run"] = pd.Timestamp.now(tz="UTC")
            status.write("**News** (Alpha Vantage)")
            news_result, news_message = automation.update_news(conn, log=status.write)
        failed = price_result == "failed" or news_result == "failed"
        status.update(label="Update finished with problems" if failed else "Update finished",
                      state="error" if failed else "complete")
    st.cache_data.clear()
    st.rerun()


def live_data_status():
    '''Sidebar panel: how fresh prices and news are, the last runs, and "Update now".'''
    with data.connect() as conn:
        fresh, runs = automation.freshness(conn)
    st.markdown("**Data**")
    last_price = pd.to_datetime(fresh["latest_price"]).max()
    last_article = pd.to_datetime(fresh["latest_article"]).max()
    news_run = runs["news"]
    news_failing = news_run is not None and news_run[1] == "failed"
    price_text = f"{last_price:%b %d}" if pd.notna(last_price) else "none"
    news_text = f"{last_article:%b %d}" if pd.notna(last_article) else "none"
    st.markdown(
        f"Prices collected to **{price_text}**  \n"
        f"News collected to " + (f":orange[**{news_text}**]" if news_failing else f"**{news_text}**")
    )
    for job, name in (("prices", "Prices"), ("news", "News")):
        run = runs[job]
        if run:
            finished_at, result, message = run
            icon = {"ok": "✅", "partial": "🟡"}.get(result, "⚠️")
            st.caption(f"{icon} {name}, {ny_time(finished_at)}: {message}")
    if st.button("Update now", width="stretch",
                 help="Downloads new closing prices from yfinance, then asks Alpha Vantage for "
                      "new articles and scores them with FinBERT. News can take several minutes."):
        run_update()


def ny_time(utc_text):
    return pd.Timestamp(utc_text).tz_convert("America/New_York").strftime("%b %d, %I:%M %p ET")


# ---------------- plain-language helpers ----------------

def mood_label(score, arrows=False):
    if pd.isna(score):
        return "No news"
    for low, high, word, arrow_word in MOOD_ZONES:
        if score < high or high == MOOD_ZONES[-1][1]:
            return arrow_word if arrows else word
    return "Bullish"


def vs_usual_words(diff):
    if pd.isna(diff):
        return "no news"
    if abs(diff) < 0.03:
        return "about usual"
    return "more positive than usual" if diff > 0 else "more negative than usual"


def move_size(move, typical):
    '''A move is judged against this stock's own typical day, not a fixed number.'''
    if pd.isna(move):
        return ""
    size = abs(move)
    if size <= typical:
        return "a normal day"
    if size <= 2 * typical:
        return "bigger than usual"
    return "a very big move"


def correlation_strength(rho):
    size = abs(rho)
    if size < 0.1:
        return "none"
    if size < 0.3:
        return "weak"
    if size < 0.5:
        return "moderate"
    return "strong"


def day_label(date):
    return f"{date:%a %b %d}"


def pct(value):
    return "n/a" if pd.isna(value) else f"{value:+.2f}%"


def colored_pct(value):
    '''Markdown for a % move in the theme's green (up) or orange (down).'''
    if pd.isna(value):
        return "n/a"
    return f":{'green' if value >= 0 else 'orange'}[{pct(value)}]"


def rho_text(rho, p_value):
    '''+0.55, or +0.13* when it could be luck.'''
    return f"{rho:+.2f}" + ("" if p_value < 0.05 else "*")


def sector_verdict(own, sector):
    '''What happens to the link once the sector's move is removed, in a few words.'''
    own_real, sector_real = own["same_day_p"] < 0.05, sector["same_day_p"] < 0.05
    if own_real and sector_real:
        return "Holds: it's company news"
    if own_real:
        return "Fades: mostly sector news"
    if sector_real:
        return "Appears only vs. the sector"
    return "No link either way"


# ---------------- charts ----------------

def scale_meter(zones, value, domain, value_text, usual=None, axis_format=".2f"):
    '''A horizontal "where does this number fall?" bar: shaded zones plus a marker.

    zones: list of (start, end, label, color, opacity).
    '''
    lo, hi = domain
    zone_df = pd.DataFrame(zones, columns=["start", "end", "label", "color", "opacity"])
    zone_df["start"] = zone_df["start"].clip(lo, hi)
    zone_df["end"] = zone_df["end"].clip(lo, hi)
    zone_df["mid"] = (zone_df["start"] + zone_df["end"]) / 2
    x_scale = alt.Scale(domain=[lo, hi], nice=False)

    band = alt.Chart(zone_df).mark_rect(stroke=PAGE_BG, strokeWidth=2).encode(
        x=alt.X("start:Q", scale=x_scale, title=None, axis=None),
        x2="end:Q",
        y=alt.value(18), y2=alt.value(48),
        color=alt.Color("color:N", scale=None),
        opacity=alt.Opacity("opacity:Q", scale=None),
        tooltip=[alt.Tooltip("label:N", title="Zone"),
                 alt.Tooltip("start:Q", title="From", format=axis_format),
                 alt.Tooltip("end:Q", title="To", format=axis_format)],
    )
    labels = alt.Chart(zone_df).mark_text(fontSize=11).encode(
        x=alt.X("mid:Q", title=None), y=alt.value(33), text="label:N",
    )
    # Cutoff values under each boundary between zones
    cuts = zone_df.iloc[1:].copy()
    cuts["text"] = cuts["start"].map(lambda v: format(v, axis_format))
    cut_labels = alt.Chart(cuts).mark_text(fontSize=10, color=MUTED_COLOR).encode(
        x=alt.X("start:Q", title=None), y=alt.value(58), text="text:N",
    )
    layers = [band, labels, cut_labels]

    if usual is not None:
        usual_df = pd.DataFrame({"x": [float(np.clip(usual, lo, hi))], "text": ["usual"]})
        layers += [
            alt.Chart(usual_df).mark_rule(strokeDash=[4, 3], strokeWidth=1.5, color=MUTED_COLOR)
               .encode(x=alt.X("x:Q", title=None), y=alt.value(14), y2=alt.value(52)),
            alt.Chart(usual_df).mark_text(fontSize=10, dy=0, color=MUTED_COLOR)
               .encode(x=alt.X("x:Q", title=None), y=alt.value(72), text="text:N"),
        ]

    marker_df = pd.DataFrame({"x": [float(np.clip(value, lo, hi))], "text": [value_text]})
    layers += [
        alt.Chart(marker_df).mark_rule(strokeWidth=3, color=MOOD_DOT_COLOR).encode(
            x=alt.X("x:Q", title=None), y=alt.value(12), y2=alt.value(54)),
        alt.Chart(marker_df).mark_text(fontSize=12, fontWeight="bold").encode(
            x=alt.X("x:Q", title=None), y=alt.value(4), text="text:N"),
    ]
    return alt.layer(*layers).properties(height=80)


def zero_line(title, dashed=False):
    # Layered charts merge axis titles, so the helper line carries the same title
    return alt.Chart(pd.DataFrame({"y": [0]})).mark_rule(
        color=RULE_COLOR, strokeDash=[4, 4] if dashed else []).encode(y=alt.Y("y:Q", title=title))


def explore_frame(view, mood_key, typical):
    '''One row per bar, with ready-to-read text for the tooltips.'''
    mood = view[f"{mood_key}_mood"]
    diff = view[f"{mood_key}_vs_normal"]
    move = view["return_pct"]
    # % change since the close just before the range, so the first bar's own move counts
    start_close = view["close"].iloc[0] / (1 + move.iloc[0] / 100) if pd.notna(move.iloc[0]) \
        else view["close"].iloc[0]
    change = (view["close"] / start_close - 1) * 100
    return pd.DataFrame({
        "date": [d.strftime("%Y-%m-%d") for d in view.index],
        "day": [d.strftime("%b %d") for d in view.index],
        "when": [day_label(d) for d in view.index],
        "close": view["close"].to_numpy(),
        "change": change.to_numpy(),
        "move": move.to_numpy(),
        "diff": diff.to_numpy(),
        "articles": view["articles"].to_numpy(),
        "change_text": [pct(c) for c in change],
        "move_text": [f"{pct(m)} ({move_size(m, typical)})" if pd.notna(m) else "n/a" for m in move],
        "mood_text": [f"{mood_label(m)} ({m:+.2f}), {vs_usual_words(d)}" if pd.notna(m) else "No news"
                      for m, d in zip(mood, diff)],
    })


TOOLTIP = [
    alt.Tooltip("when:N", title="Date"),
    alt.Tooltip("close:Q", title="Closing price", format="$,.2f"),
    alt.Tooltip("change_text:N", title="Change since range start"),
    alt.Tooltip("move_text:N", title="Stock move"),
    alt.Tooltip("mood_text:N", title="News mood"),
    alt.Tooltip("articles:Q", title="Articles"),
]


def x_axis(df):
    # An explicit domain keeps the days in order: otherwise a layer filtered to the
    # selected day would put that day first on the axis. No padding, so each day's
    # invisible hit area fills its whole slot and a click never lands in a gap;
    # the visible bars are drawn narrower instead (BAR_WIDTH).
    return alt.X("day:O", sort=None, title=None,
                 scale=alt.Scale(domain=list(df["day"]), paddingInner=0, paddingOuter=0.2),
                 axis=alt.Axis(labelAngle=0, labelOverlap="parity", ticks=False, domain=False))


BAR_WIDTH = alt.RelativeBandSize(0.65)    # visible bars use 65% of each day's slot


def hover_layers(df, x, height, params=()):
    '''A full-height invisible hit area per bar (tooltip, hover line, and any click params).'''
    hover = alt.selection_point(on="pointerover", fields=["day"], empty=False, clear="pointerout")
    rule = alt.Chart(df).mark_rule(color=RULE_COLOR, strokeDash=[3, 3]).encode(x=x) \
        .transform_filter(hover)
    catcher = alt.Chart(df).mark_bar(opacity=0).encode(
        x=x, y=alt.value(0), y2=alt.value(height), tooltip=TOOLTIP,
    ).add_params(hover, *params)
    return [rule, catcher]


def change_chart(df, selected):
    '''% change since the start of the range: a line over a light area, 0% dashed.'''
    x = x_axis(df)
    color = UP_COLOR if df["change"].iloc[-1] >= 0 else DOWN_COLOR
    title = "Change (%)"
    y = alt.Y("change:Q", title=title, axis=alt.Axis(labelExpr="datum.label + '%'", tickCount=5))
    base = alt.Chart(df)
    area = base.mark_area(color=color, opacity=0.12).encode(x=x, y=y, y2=alt.datum(0))
    line = base.mark_line(color=color, strokeWidth=2).encode(x=x, y=y)
    picked = base.transform_filter(alt.datum.date == selected)
    marker = [picked.mark_rule(color=RULE_COLOR).encode(x=x),
              picked.mark_point(filled=True, size=90, color=color, stroke=PAGE_BG, strokeWidth=2)
                    .encode(x=x, y=y)]
    return alt.layer(area, zero_line(title, dashed=True), line, *marker,
                     *hover_layers(df, x, 220)).properties(height=220)


def daily_bars(df, field, title, colors, selected, axis_format, min_limit, suffix="", show_dates=True):
    '''One bar per day around a zero line: green/blue above, orange/slate below.

    The selected day gets a background column. Clicking a day sets the `pick`
    selection, which the page reads back through an on_select callback.
    '''
    x = x_axis(df)
    if not show_dates:
        x = x.axis(None)
    height = 170
    values = df[field]
    limit = max(values.abs().max(skipna=True) if values.notna().any() else 0, min_limit) * 1.15
    # nice=False: otherwise Vega rounds the axis out (e.g. ±1.4 to ±2) and squashes the bars
    y = alt.Y(f"{field}:Q", title=title, scale=alt.Scale(domain=[-limit, limit], nice=False),
              axis=alt.Axis(format=axis_format, tickCount=5, labelExpr=f"datum.label + '{suffix}'"))
    pick = alt.selection_point(name="pick", fields=["date"], on="click", empty=False)
    # Background column behind the selected day, spanning the plot from top to bottom
    highlight = alt.Chart(df).transform_filter(alt.datum.date == selected) \
        .transform_calculate(top=f"{limit}", bottom=f"{-limit}") \
        .mark_bar(color=SELECTED_BG, width=alt.RelativeBandSize(0.9)) \
        .encode(x=x, y=alt.Y("top:Q", title=title), y2="bottom:Q")
    bars = alt.Chart(df).transform_filter(f"isValid(datum.{field})").mark_bar(cornerRadius=3, width=BAR_WIDTH).encode(
        x=x, y=y,
        color=alt.condition(f"datum.{field} >= 0", alt.value(colors[0]), alt.value(colors[1])),
    )
    return alt.layer(highlight, bars, zero_line(title), *hover_layers(df, x, height, params=[pick])) \
        .properties(height=height)


def scatter_chart(sessions, mood_col, return_col, mood_name):
    df = sessions[[mood_col, return_col]].dropna().rename(
        columns={mood_col: "mood", return_col: "move"}).rename_axis("date").reset_index()
    df["when"] = df["date"].dt.strftime("%a %b %d, %Y")
    df["mood_word"] = df["mood"].map(mood_label)
    move_title = "Move that day (%)" if return_col == "return_pct" else "Move vs. sector that day (%)"
    base = alt.Chart(df)
    dots = base.mark_circle(size=60, opacity=0.75, stroke=PAGE_BG, strokeWidth=1).encode(
        x=alt.X("mood:Q", title=f"Average {mood_name} news mood that day", scale=alt.Scale(zero=False)),
        y=alt.Y("move:Q", title=move_title),
        color=alt.condition("datum.move >= 0", alt.value(UP_COLOR), alt.value(DOWN_COLOR)),
        tooltip=[alt.Tooltip("when:N", title="Date"),
                 alt.Tooltip("mood:Q", title="News mood", format="+.2f"),
                 alt.Tooltip("mood_word:N", title="Mood in words"),
                 alt.Tooltip("move:Q", title="Stock move (%)", format="+.2f")],
    )
    trend = base.transform_regression("mood", "move").mark_line(color=LINE_COLOR, strokeWidth=2) \
        .encode(x="mood:Q", y="move:Q")
    return alt.layer(zero_line(move_title), dots, trend).properties(height=360).interactive()


def lag_chart(lags):
    df = lags.copy()
    df["label"] = [("same day" if lag == 0 else f"{lag:+d}") for lag in df["lag"]]
    df["meaning"] = [
        "News and move on the same day" if lag == 0 else
        (f"News came {lag} day{'s' if lag > 1 else ''} BEFORE the move" if lag > 0 else
         f"Price moved {-lag} day{'s' if lag < -1 else ''} BEFORE the news")
        for lag in df["lag"]
    ]
    df["verdict"] = np.where(df["p_value"] < 0.05, "Unlikely to be luck", "Could just be luck")
    df["strength"] = df["rho"].map(correlation_strength)
    return alt.Chart(df).mark_bar(cornerRadiusEnd=3).encode(
        x=alt.X("label:O", sort=list(df["label"]), title="← price moved first · news came first →",
                axis=alt.Axis(labelAngle=0)),
        y=alt.Y("rho:Q", title="Correlation"),
        color=alt.condition("datum.p_value < 0.05", alt.value(LINE_COLOR), alt.value(FAINT_COLOR)),
        tooltip=[alt.Tooltip("meaning:N", title="What this bar means"),
                 alt.Tooltip("rho:Q", title="Correlation", format="+.2f"),
                 alt.Tooltip("strength:N", title="Strength"),
                 alt.Tooltip("p_value:Q", title="p-value", format=".3f"),
                 alt.Tooltip("verdict:N", title="Verdict")],
    ).properties(height=260)


# ---------------- page ----------------

if not os.path.exists(data.DB_PATH):
    st.error(f"No data found in {data.DB_PATH}.")
    st.stop()

if LIVE:
    auto_update_prices()

if "ticker" not in st.session_state:
    st.session_state.ticker = data.TICKERS[0]

with st.sidebar:
    st.markdown("### News Mood")
    st.caption("Does good or bad news line up with a stock going up or down?")

    # One button per stock, showing its last move; the selected one is highlighted
    for t in data.TICKERS:
        last = get_buckets(t, "D", 0.5, True)["return_pct"].dropna()
        move = colored_pct(last.iloc[-1]) if not last.empty else ""
        name = STOCKS.get(t, {}).get("name", t)
        if st.button(f"**{t}** · {name} &nbsp; {move}", key=f"stock-{t}", width="stretch",
                     type="primary" if t == st.session_state.ticker else "secondary"):
            st.session_state.ticker = t
            st.rerun()

    with st.expander("Settings"):
        article_setting = st.radio(
            "Which articles count?", list(data.RELEVANCE),
            help="Most articles that mention a stock are market roundups listing several companies. "
                 "'Only articles about the company' keeps articles Alpha Vantage rates 0.9+ relevant.",
        )
        exclude_filings = st.checkbox(
            "Hide automated fund-filing articles", value=True,
            help="Auto-generated posts like '97,992 Apple shares sold by BNP Paribas'. "
                 "They are about the stock but contain no news.",
        )
        mood_name = st.radio(
            "Measure news mood with", list(MOOD_SOURCES),
            help="Alpha Vantage scores each article itself. FinBERT is an AI model trained on "
                 "financial text that reads each article's summary. They often disagree a little.",
        )

    # ---- data status ----
    with st.container(border=True):
        if LIVE:
            live_data_status()
        else:
            st.markdown("**Data**")
            st.caption(f"Final dataset, up to **{pd.Timestamp(data.DATA_END):%b %d, %Y}**. "
                       "News collection ended that day, when Alpha Vantage made news a premium "
                       "feature, so the project stops there too.")

    st.caption("For learning only. This is not investment advice.")

ticker = st.session_state.ticker
relevance = data.RELEVANCE[article_setting]
mood_key = MOOD_SOURCES[mood_name]
mood_column = "alpha_vantage" if mood_key == "av" else "finbert"
info = STOCKS.get(ticker, {"name": ticker, "sector": "", "about": ""})

daily = get_buckets(ticker, "D", relevance, exclude_filings)
if daily.empty:
    st.error(f"No price data for {ticker}.")
    st.stop()

# A stock's "normal" day, used everywhere to judge whether a move is big
typical_move = float(daily["return_pct"].abs().median())
usual_mood = float(daily[f"{mood_key}_mood"].median())

recent = daily[daily["articles"] > 0].tail(5)
recent_mood = (recent[f"{mood_key}_mood"] * recent["articles"]).sum() / recent["articles"].sum()

# ---- header: name on the left, range picker on the right ----
head_left, head_right = st.columns([3, 2], vertical_alignment="bottom")
with head_left:
    st.caption(info["sector"])
    st.title(f"{info['name']} ({ticker})")
with head_right:
    choice = st.segmented_control(
        "Time range", RANGES, default="1M", label_visibility="collapsed", width="stretch",
        help="Applies to Overview and Headlines. Evidence always uses all the data.") or "1M"

if ticker in data.COMPLETE_FROM:
    st.caption(f"{ticker} starts on {data.COMPLETE_FROM[ticker]}: its news collection was "
               "incomplete before that date.")

# ---- the four cards ----
stats = stock_stats(ticker, relevance, exclude_filings, mood_column)
card1, card2, card3, card4 = st.columns(4)
card1.metric("Last close", f"${daily['close'].iloc[-1]:,.2f}",
             delta=f"{pct(daily['return_pct'].iloc[-1])} on {daily.index[-1]:%b %d}", border=True,
             help="Price when the market closed. The small number is the change from the day before.")
card2.metric("Recent news mood", f"{recent_mood:+.2f}",
             delta=vs_usual_words(recent_mood - usual_mood).capitalize(),
             delta_color="off", delta_arrow="off", border=True,
             help=f"Average {mood_name} score over the last {len(recent)} days with news, from −1 "
                  f"(very negative) to +1 (very positive), compared with {ticker}'s usual mood "
                  f"({usual_mood:+.2f}).")
if stats:
    own = stats["own"]
    card3.metric("Same-day link", rho_text(own["same_day_rho"], own["same_day_p"]),
                 delta=f"{correlation_strength(own['same_day_rho']).capitalize()} · "
                       + ("unlikely to be luck" if own["same_day_p"] < 0.05 else "could be luck"),
                 delta_color="off", delta_arrow="off", border=True,
                 help="Rank correlation between each trading day's news mood and that day's move, "
                      "over the whole history. * means it could be luck (p ≥ 0.05).")
    sector = stats["sector"]
    if sector:
        card4.metric(f"Minus sector ({data.BENCHMARKS[ticker]})",
                     rho_text(sector["same_day_rho"], sector["same_day_p"]),
                     delta=sector_verdict(own, sector), delta_color="off", delta_arrow="off", border=True,
                     help="The same correlation, after subtracting the sector fund's move each day. "
                          "What's left is what's special about this company.")
    else:
        card4.metric("Minus sector", "n/a", border=True,
                     help="Needs sector prices: run `python -m live_pipeline.automation prices`.")
else:
    card3.metric("Same-day link", "n/a", border=True,
                 help=f"Needs at least {analysis.MIN_DAYS} trading days of news.")
    card4.metric("Minus sector", "n/a", border=True)

# ---- range used by Overview and Headlines ----
view = daily[daily.index >= data.range_start(daily.index, choice)]
# The close the range's % change starts from: the trading day just before the range
before = daily.index[daily.index < view.index[0]]
range_from = before[-1] if len(before) else view.index[0]
frame = explore_frame(view, mood_key, typical_move)

# The day picked by clicking either daily chart. Each chart's click is copied into
# pick_key by remember_pick, so the most recent click wins. Switching stock or range
# starts again on the latest day.
pick_key = f"picked-{ticker}-{choice}"
move_chart_key = f"moves-{ticker}-{choice}"
mood_chart_key = f"mood-{ticker}-{choice}-{relevance}-{exclude_filings}-{mood_key}"


def remember_pick(chart_key):
    try:
        points = st.session_state[chart_key]["selection"]["pick"]
    except (KeyError, TypeError):
        return
    if points:
        st.session_state[pick_key] = points[0]["date"]


selected = st.session_state.get(pick_key)
if selected not in set(frame["date"]):
    selected = frame["date"].iloc[-1]
selected_ts = pd.Timestamp(selected)

tab_overview, tab_news, tab_evidence, tab_learn = st.tabs(["Overview", "Headlines", "Evidence", "Learn"])

# ---------------- Overview ----------------
with tab_overview:
    total_change = frame["change"].iloc[-1]
    selected_row = frame[frame["date"] == selected].iloc[0]

    with st.container(border=True):
        left, right = st.columns([3, 2], vertical_alignment="bottom")
        left.caption(f"% change over the last {RANGE_NAMES[choice]}: from the {range_from:%b %d} close "
                     f"to the {view.index[-1]:%b %d} close")
        right.markdown(
            f"<div style='text-align: right'>{selected_row['day']}: "
            f"<b style='color: {UP_COLOR if selected_row['change'] >= 0 else DOWN_COLOR}'>"
            f"{pct(selected_row['change'])}</b> &nbsp;·&nbsp; {RANGE_NAMES[choice]}: "
            f"<b style='font-size: 1.3em; color: {UP_COLOR if total_change >= 0 else DOWN_COLOR}'>"
            f"{pct(total_change)}</b></div>", unsafe_allow_html=True)
        st.altair_chart(change_chart(frame, selected), width="stretch")

    with st.container(border=True):
        st.caption(f"**Price move each day.** **Click a day** in either chart to explain it; "
                   "hover for details.")
        st.altair_chart(daily_bars(frame, "move", "Move (%)", (UP_COLOR, DOWN_COLOR), selected,
                                   ".0f", min_limit=1.0, suffix="%", show_dates=False),
                        width="stretch", key=move_chart_key,
                        on_select=partial(remember_pick, move_chart_key), selection_mode="pick")
        st.caption(f"**News mood vs. {ticker}'s usual**, scored by {mood_name} "
                   f"({article_setting.lower()}). Above 0: more upbeat than usual. "
                   "No bar: no news that day.")
        st.altair_chart(daily_bars(frame, "diff", "Mood vs. usual", (MOOD_UP_COLOR, MOOD_DOWN_COLOR),
                                   selected, "+.2f", min_limit=0.05),
                        width="stretch", key=mood_chart_key,
                        on_select=partial(remember_pick, mood_chart_key), selection_mode="pick")

        row = view.loc[selected_ts]
        mood = row[f"{mood_key}_mood"]
        if pd.isna(mood):
            news_words = "No news in the database for this day."
        else:
            news_words = (f"News mood {mood:+.2f} ({mood_label(mood).lower()}), "
                          f"{vs_usual_words(row[f'{mood_key}_vs_normal'])}, "
                          f"{int(row['articles'])} articles.")
        st.markdown(f"**{day_label(selected_ts)}** &nbsp; {colored_pct(row['return_pct'])} "
                    f"&nbsp; {move_size(row['return_pct'], typical_move).capitalize()}. {news_words} "
                    f"Read them in **Headlines**.")

    compared = view[(view["articles"] > 0) & view["return_pct"].notna() & (view["return_pct"] != 0)]
    agree = int((np.sign(compared[f"{mood_key}_vs_normal"]) == np.sign(compared["return_pct"])).sum())
    moves = view["return_pct"].dropna()
    with st.expander(f"Summary of this {RANGE_NAMES[choice]}"):
        bullets = [f"Mood and price moved **the same way on {agree} of {len(compared)} days**. "
                   f"Pure chance would land around half ({len(compared) / 2:.0f})."]
        if not moves.empty:
            best, worst = moves.idxmax(), moves.idxmin()
            if moves.max() > 0:
                bullets.append(f"Best day: **{day_label(best)}**, {pct(moves.max())}, "
                               f"news was {mood_label(view.loc[best, f'{mood_key}_mood']).lower()}.")
            if moves.min() < 0:
                bullets.append(f"Worst day: **{day_label(worst)}**, {pct(moves.min())}, "
                               f"news was {mood_label(view.loc[worst, f'{mood_key}_mood']).lower()}.")
            big = int((moves.abs() > 2 * typical_move).sum())
            bullets.append(f"**{big}** very big day{'s' if big != 1 else ''} "
                           f"(more than twice a normal move of ±{typical_move:.1f}%).")
        st.markdown("\n".join(f"- {b}" for b in bullets))
        st.caption("This only describes this range. A few weeks can match by luck; "
                   "the Evidence tab checks every trading day to see whether the link is real.")

    with st.expander("Numbers behind these charts"):
        shown = view[["articles", "av_mood", "fb_mood", f"{mood_key}_vs_normal", "close", "return_pct"]].copy()
        shown.index = [day_label(d) for d in shown.index]
        st.dataframe(
            shown.iloc[::-1],
            column_config={
                "articles": "Articles",
                "av_mood": st.column_config.NumberColumn("Alpha Vantage mood", format="%+.3f"),
                "fb_mood": st.column_config.NumberColumn("FinBERT mood", format="%+.3f"),
                f"{mood_key}_vs_normal": st.column_config.NumberColumn("Mood vs. usual", format="%+.3f"),
                "close": st.column_config.NumberColumn("Close", format="$%.2f"),
                "return_pct": st.column_config.NumberColumn("Move (%)", format="%+.2f"),
            },
        )

# ---------------- Headlines ----------------
with tab_news:
    st.caption(f"Pick a day to read the articles behind it. It starts on the day "
               "selected in Overview.")

    def option_label(d):
        r = view.loc[d]
        arrow = "▲" if pd.notna(r["return_pct"]) and r["return_pct"] >= 0 else "▼"
        return (f"{day_label(d)}  ·  {arrow} {pct(r['return_pct'])}  ·  "
                f"{int(r['articles'])} articles")

    options = list(view.index[::-1])
    picked = st.selectbox(f"Choose a day", options, format_func=option_label,
                          index=options.index(selected_ts), key=f"headlines-{ticker}-{choice}-{selected}")
    news = get_headlines(ticker, picked, picked, relevance, exclude_filings)
    row = view.loc[picked]

    col1, col2, col3 = st.columns(3)
    col1.metric("Stock move", pct(row["return_pct"]),
                help=f"Judged against a normal day (±{typical_move:.1f}%): "
                     f"{move_size(row['return_pct'], typical_move)}.", border=True)
    col2.metric("News mood", mood_label(row[f"{mood_key}_mood"]),
                delta=f"{row[f'{mood_key}_vs_normal']:+.2f} vs. usual"
                if pd.notna(row[f"{mood_key}_vs_normal"]) else None, border=True)
    col3.metric("Articles", len(news), border=True)

    if news.empty:
        st.info("No articles for this period with the current settings.")
    else:
        shown = news[["published_ny", "source", "title", "relevance", "av", "fb", "url"]].head(100).copy()
        shown.insert(3, "tone", shown["av"].map(lambda s: mood_label(s, arrows=True)))
        st.dataframe(
            shown,
            hide_index=True,
            column_config={
                "published_ny": "Published (New York)",
                "source": "Source",
                "title": st.column_config.TextColumn("Headline", width="large"),
                "tone": st.column_config.TextColumn("Tone", help="Alpha Vantage's score in words"),
                "relevance": st.column_config.ProgressColumn(
                    "About the company?", min_value=0, max_value=1, format="%.2f",
                    help="1.0 = the article is all about this company; "
                         "low = it was only mentioned in passing."),
                "av": st.column_config.NumberColumn("Alpha Vantage", format="%+.2f"),
                "fb": st.column_config.NumberColumn("FinBERT", format="%+.2f"),
                "url": st.column_config.LinkColumn("Link", display_text="Open"),
            },
        )
        st.caption("Articles most about the company come first. "
                   "News published after the 4pm New York close counts toward the next trading day.")

# ---------------- Evidence ----------------
with tab_evidence:
    st.markdown("#### All three stocks")
    st.caption("Rank correlation between each trading day's news mood and that day's move, over the "
               f"whole history ({article_setting.lower()}, {mood_name}). * = could be luck (p ≥ 0.05).")
    rows = []
    for t in data.TICKERS:
        s = stock_stats(t, relevance, exclude_filings, mood_column)
        if s is None:
            continue
        own, sec = s["own"], s["sector"]
        rows.append({
            "Stock": t,
            "Days": own["days"],
            "Same day": rho_text(own["same_day_rho"], own["same_day_p"]),
            "Minus sector": rho_text(sec["same_day_rho"], sec["same_day_p"]) if sec else "n/a",
            "Next day": rho_text(own["next_day_rho"], own["next_day_p"]),
            "What it means": sector_verdict(own, sec) if sec else "",
        })
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

    st.markdown(f"#### {info['name']} in detail")
    sessions = get_sessions(ticker, relevance, exclude_filings)

    if len(sessions) < analysis.MIN_DAYS:
        st.info(f"Only {len(sessions)} trading days of news for {ticker} with these settings. "
                f"Correlation needs at least {analysis.MIN_DAYS} to mean anything.")
    else:
        sector_symbol = data.BENCHMARKS.get(ticker)
        has_sector = ("excess_return_pct" in sessions
                      and sessions["excess_return_pct"].notna().sum() >= analysis.MIN_DAYS)
        compare = st.radio(
            "Compare the news mood against",
            ["The stock's own move", f"The stock's move minus its sector ({sector_symbol})"],
            horizontal=True, disabled=not has_sector,
            help="Subtracting the sector removes days when every chip or tech stock moved "
                 "together, leaving only what is special about this company.",
        )
        if not has_sector:
            st.caption("Run `python -m live_pipeline.automation prices` once to unlock the sector comparison.")
        return_col = "excess_return_pct" if has_sector and compare.startswith("The stock's move minus") \
            else "return_pct"

        detail, lags = get_stats(sessions, mood_column, return_col)
        same_day_real = detail["same_day_p"] < 0.05
        next_day_real = detail["next_day_p"] < 0.05

        # ---- the bottom line first ----
        if same_day_real and next_day_real:
            st.success(f"**Bottom line:** over {detail['days']} trading days, {ticker}'s news mood and "
                       "price went together, and today's mood also lined up with tomorrow's move.")
        elif same_day_real:
            st.success(f"**Bottom line:** over {detail['days']} trading days, good-news days and up-days "
                       f"for {ticker} tended to happen together. But the news did **not** predict "
                       "tomorrow's move, so it mostly describes what the price already did.")
        else:
            st.info(f"**Bottom line:** over {detail['days']} trading days, there is no clear link between "
                    f"{ticker}'s news mood and its daily move. Any match you see could be luck.")

        strength_zones = [
            (0.0, 0.1, "none", LINE_COLOR, 0.08),
            (0.1, 0.3, "weak", LINE_COLOR, 0.2),
            (0.3, 0.5, "moderate", LINE_COLOR, 0.35),
            (0.5, 1.0, "strong", LINE_COLOR, 0.5),
        ]
        hit_zones = [
            (0.35, 0.45, "opposite", DOWN_COLOR, 0.3),
            (0.45, 0.55, "coin flip", MUTED_COLOR, 0.2),
            (0.55, 0.65, "slight edge", UP_COLOR, 0.3),
            (0.65, 0.75, "strong edge", UP_COLOR, 0.55),
        ]

        def luck_badge(p):
            return (f"✅ Unlikely to be luck (p = {p:.3f})" if p < 0.05
                    else f"⚪ Could just be luck (p = {p:.3f})")

        col1, col2, col3 = st.columns(3)
        with col1, st.container(border=True):
            rho = detail["same_day_rho"]
            st.metric("Same-day link", correlation_strength(rho).capitalize(),
                      help="Rank correlation between a day's news mood and that day's move. "
                           "−1 to +1; 0 means no relationship.")
            st.altair_chart(scale_meter(strength_zones, abs(rho), (0, 0.6),
                                        f"{rho:+.2f}", axis_format=".1f"), width="stretch")
            st.caption(luck_badge(detail["same_day_p"]))
            st.caption("Positive means nicer news came with up days." if rho >= 0 else
                       "Negative means nicer news came with *down* days.")
        with col2, st.container(border=True):
            hit = detail["hit_rate"]
            st.metric("Direction match", f"{hit:.0%}",
                      help="Days where above-normal mood came with an up day, or below-normal "
                           "with a down day. A coin flip gets 50%.")
            st.altair_chart(scale_meter(hit_zones, hit, (0.35, 0.75), f"{hit:.0%}", usual=0.5,
                                        axis_format=".0%"), width="stretch")
            st.caption("50% is what guessing gets you (dashed line). Above 55% starts to be interesting.")
        with col3, st.container(border=True):
            rho_next = detail["next_day_rho"]
            st.metric("Predicts tomorrow?", correlation_strength(rho_next).capitalize(),
                      help="Today's mood against tomorrow's move. This is the one that would mean "
                           "the news predicts the price.")
            st.altair_chart(scale_meter(strength_zones, abs(rho_next), (0, 0.6),
                                        f"{rho_next:+.2f}", axis_format=".1f"),
                            width="stretch")
            st.caption(luck_badge(detail["next_day_p"]))
            st.caption("This would be the useful one for traders, and it is usually close to zero.")

        st.caption(
            "**How to read these:** correlation strength 0–0.1 = none, 0.1–0.3 = weak, "
            "0.3–0.5 = moderate, above 0.5 = strong. The p-value is how often shuffled, "
            "meaningless data would look this strong; below 0.05 (1 in 20) we call it real. "
            f"News published before the market opened {'**did**' if detail['before_open_p'] < 0.05 else '**did not**'} "
            f"line up with that day's move (correlation {detail['before_open_rho']:+.2f}, "
            f"p = {detail['before_open_p']:.3f})."
        )

        with st.container(border=True):
            st.markdown("**Each dot is one trading day**")
            st.altair_chart(scatter_chart(sessions, mood_column, return_col, mood_name), width="stretch")
            st.caption("Dots to the right had nicer news; dots higher up were better days for the stock. "
                       "If news moved the price, the dots would slope up from left to right like the blue "
                       "trend line. A flat line means no link. Hover a dot for its date; scroll to zoom.")

        with st.container(border=True):
            st.markdown("**Which comes first, the news or the move?**")
            st.altair_chart(lag_chart(lags), width="stretch")
            st.caption("Each bar compares news on one day with the price move a few days earlier or later. "
                       "Blue bars are unlikely to be luck; gray bars could be. Only blue bars on the "
                       "**right** would mean the news predicts the price. Bars on the left mean the "
                       "news is reacting to moves that already happened.")

        with st.expander("Alpha Vantage vs. FinBERT"):
            both = (get_stats(sessions, "alpha_vantage", return_col)[0],
                    get_stats(sessions, "finbert", return_col)[0])
            st.dataframe(pd.DataFrame({
                "Same-day correlation": [s["same_day_rho"] for s in both],
                "p-value": [s["same_day_p"] for s in both],
                "Direction match": [s["hit_rate"] for s in both],
            }, index=["Alpha Vantage", "FinBERT"]).round(3))
            st.caption("Two different ways of scoring the same articles. "
                       "If both agree, the result is more trustworthy.")

# ---------------- Learn ----------------
with tab_learn:
    st.markdown("#### The stocks")
    cols = st.columns(len(data.TICKERS))
    for col, t in zip(cols, data.TICKERS):
        s = STOCKS.get(t, {"name": t, "sector": "", "about": ""})
        with col, st.container(border=True):
            st.markdown(f"**{s['name']} ({t})**")
            st.caption(s["sector"])
            st.write(s["about"])
            if t in data.BENCHMARKS:
                st.caption(f"Compared against sector fund **{data.BENCHMARKS[t]}**.")

    st.markdown("#### What does it all mean?")
    st.markdown(f"""
| Term | Plain meaning | What's good / normal? |
|---|---|---|
| **Closing price** | The stock's price when the market closed at 4pm New York time. | Higher than before means the stock gained value. |
| **% change** | How far the price has gone up or down since the start of the range you picked. | 0% is where the range started. |
| **Daily move (%)** | How much the closing price changed from the day before. | Depends on the stock. {ticker}'s normal day is about ±{typical_move:.1f}%. More than double that is a big day. |
| **News mood / sentiment** | A score of how positive or negative an article sounds, from −1 to +1. | Above +0.15 positive, below −0.15 negative, in between neutral. |
| **Bullish / bearish** | Bullish = expecting the price to rise (a bull charges up). Bearish = expecting it to fall (a bear swipes down). | Neither is "good" by itself: it's an opinion in the news. |
| **Mood vs. usual** | Today's mood minus the stock's normal mood. News is almost always a bit positive, so this shows what stood out. | Above 0 = nicer news than normal, below 0 = gloomier. |
| **Relevance** | How much an article is about this company (0 to 1). | 0.9+ means really about the company; 0.5 means mentioned in a roundup. |
| **Fund-filing articles** | Auto-written posts like "fund X bought 1,000 shares". | Usually best hidden: they carry no real news. |
| **Correlation** | How closely two things move together, from −1 to +1. | 0–0.1 none, 0.1–0.3 weak, 0.3–0.5 moderate, 0.5+ strong. In stock markets even 0.2 is notable. |
| **p-value** | The chance that shuffled, meaningless data looks this strong. | Below 0.05 = unlikely to be luck. Above = could be luck. |
| **Direction match** | Share of days where nicer-than-usual news came with an up day (or gloomier with a down day). | 50% = coin flip. 55%+ is interesting. |
| **Sector fund (ETF)** | A fund holding many similar stocks: XLK for tech, SOXX for chip makers. | Subtracting it shows what moved *this* company, not its whole industry. |
| **Lag** | Comparing news on one day with the move days before or after. | Only a link with news *first* would mean news predicts price. |
""")

    st.markdown("#### Things to keep in mind")
    st.markdown(
        "- **Moving together isn't causing.** Often the price moves first and reporters write about it afterwards.\n"
        "- **Short ranges fool you.** Five days can match perfectly by luck. Trust the Evidence tab over a single week.\n"
        "- **Sentiment scores are machine guesses.** They can misread sarcasm, headlines about other companies, or mixed news.\n"
        "- **This is a school project, not trading advice.**"
    )

st.divider()
st.caption(f"Data from {daily.index[0]:%b %d} to {daily.index[-1]:%b %d, %Y}. "
           "Sources: Alpha Vantage news & sentiment, FinBERT, yfinance prices.")
