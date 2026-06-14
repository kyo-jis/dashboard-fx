import re
import os
import json
import urllib.request
import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import feedparser
from datetime import datetime, timezone, timedelta

JST = timezone(timedelta(hours=9))

st.set_page_config(
    page_title="FX Dashboard",
    page_icon="💹",
    layout="wide",
)

try:
    from streamlit_autorefresh import st_autorefresh
    _HAS_AUTOREFRESH = True
except ImportError:
    _HAS_AUTOREFRESH = False

try:
    from deep_translator import GoogleTranslator
    _HAS_TRANSLATOR = True
except ImportError:
    _HAS_TRANSLATOR = False

try:
    import anthropic as _anthropic_module
    _HAS_ANTHROPIC = True
except ImportError:
    _HAS_ANTHROPIC = False

ANTHROPIC_API_KEY: str = os.environ.get("ANTHROPIC_API_KEY", "")

# ────────────────────────────────────────────
# 定数
# ────────────────────────────────────────────

PAIRS: dict[str, dict] = {
    "USD/JPY": {"ticker": "USDJPY=X", "digits": 3},
    "EUR/JPY": {"ticker": "EURJPY=X", "digits": 3},
    "GBP/JPY": {"ticker": "GBPJPY=X", "digits": 3},
    "AUD/JPY": {"ticker": "AUDJPY=X", "digits": 3},
    "EUR/USD": {"ticker": "EURUSD=X", "digits": 5},
    "GBP/USD": {"ticker": "GBPUSD=X", "digits": 5},
    "Gold (XAU)": {"ticker": "GC=F",  "digits": 2},
}

NEWS_FEEDS = [
    {"name": "Reuters World",    "url": "https://feeds.reuters.com/reuters/worldNews",          "tag": "🌍"},
    {"name": "Reuters Business", "url": "https://feeds.reuters.com/reuters/businessNews",       "tag": "💼"},
    {"name": "BBC World",        "url": "https://feeds.bbci.co.uk/news/world/rss.xml",          "tag": "🌐"},
    {"name": "MarketWatch",      "url": "https://feeds.marketwatch.com/marketwatch/topstories/","tag": "📈"},
    {"name": "FXStreet",         "url": "https://www.fxstreet.com/rss/news",                   "tag": "💱"},
]

PERIOD_LABEL = {"1d": "1日", "5d": "5日", "1mo": "1ヶ月", "3mo": "3ヶ月"}
INTERVAL_MAP  = {"1d": "5m", "5d": "15m", "1mo": "1h", "3mo": "1d"}

# ニュース→通貨インパクトルール
# (正規表現パターン, {通貨コード: "↑"|"↓"|"?"})
# ↑=強含み  ↓=弱含み  ?=結果次第（予測困難）
IMPACT_RULES: list[tuple[str, dict[str, str]]] = [
    # 地政学リスク・紛争 → 安全資産買い
    (r"iran|israel|hamas|hezbollah|war|conflict|missile|strike|attack|sanction"
     r"|crisis|tension|middle east|ukraine|russia|nato",
     {"JPY": "↑", "Gold": "↑", "USD": "↑", "AUD": "↓", "GBP": "↓"}),

    # 停戦・緊張緩和 → リスクオン
    (r"ceasefire|peace deal|truce|de-escalat|diplomacy|agreement|optimis",
     {"JPY": "↓", "Gold": "↓", "AUD": "↑"}),

    # Fed / 米経済指標
    (r"fed|fomc|federal reserve|powell|rate hike|rate cut|basis point"
     r"|nonfarm payroll|nfp|us cpi|us inflation|us gdp|jobless claim",
     {"USD": "?"}),

    # 利上げ示唆 → USD高
    (r"hawkish|tighten|rate hike|higher for longer|50bp|75bp",
     {"USD": "↑"}),

    # 利下げ示唆 → USD安
    (r"dovish|rate cut|easing|pivot|pause|25bp cut",
     {"USD": "↓"}),

    # BOJ / 日本
    (r"boj|bank of japan|ueda|日銀|yield curve control|ycc|intervention"
     r"|yen weakness|yen strength",
     {"JPY": "?"}),

    # 日銀正常化示唆 → JPY高
    (r"boj hike|boj raise|exit ycc|normalize|tightening boj",
     {"JPY": "↑"}),

    # 日銀緩和継続 → JPY安
    (r"boj hold|boj easing|ultra.loose|negative rate",
     {"JPY": "↓"}),

    # ECB / ユーロ圏
    (r"ecb|european central bank|lagarde|eurozone|euro area|eu economy"
     r"|german|france recession",
     {"EUR": "?"}),

    # BOE / 英国
    (r"bank of england|boe|bailey|uk inflation|uk gdp|uk recession|brit",
     {"GBP": "?"}),

    # 景気後退・金融リスク → リスクオフ
    (r"recession|default|banking crisis|bank run|collapse|crash|downgrade"
     r"|stagflation|debt ceiling",
     {"JPY": "↑", "Gold": "↑", "USD": "↑", "AUD": "↓"}),

    # 景気回復・リスクオン
    (r"recovery|stimulus|gdp beat|strong growth|soft landing|trade deal",
     {"JPY": "↓", "AUD": "↑", "Gold": "↓"}),

    # 原油・エネルギー
    (r"oil price|crude|opec|energy supply|petroleum",
     {"Gold": "↑", "AUD": "↑"}),

    # 中国経済
    (r"china|pboc|yuan|rmb|chinese economy|pmi china|china gdp",
     {"AUD": "?"}),
]

# 経済指標カレンダーの影響通貨マッピング
CALENDAR_CURRENCY_MAP = {
    "USD": "USD", "EUR": "EUR", "GBP": "GBP",
    "JPY": "JPY", "AUD": "AUD", "CAD": "CAD",
    "CHF": "CHF", "NZD": "NZD",
}

IMPACT_COLOR = {"High": "#ef5350", "Medium": "#ffa726", "Low": "#78909c"}
IMPACT_LABEL = {"High": "🔴 高", "Medium": "🟡 中", "Low": "⚪ 低"}

# ────────────────────────────────────────────
# データ取得
# ────────────────────────────────────────────

def _normalize(df: pd.DataFrame) -> pd.DataFrame:
    if isinstance(df.columns, pd.MultiIndex):
        df = df.droplevel(level=1, axis=1)
    return df


@st.cache_data(ttl=30)
def fetch_price(ticker: str) -> dict:
    try:
        df = yf.download(ticker, period="2d", interval="1m", progress=False, auto_adjust=True)
        df = _normalize(df)
        close = df["Close"].dropna()
        if len(close) < 2:
            return {}
        current = float(close.iloc[-1])
        today = df.index[-1].date()
        prev = df[df.index.to_series().dt.date < today]["Close"]
        prev_close = float(prev.iloc[-1]) if not prev.empty else float(close.iloc[0])
        chg = current - prev_close
        return {"price": current, "change": chg, "change_pct": (chg / prev_close) * 100}
    except Exception:
        return {}


@st.cache_data(ttl=300)
def fetch_history(ticker: str, period: str, interval: str) -> pd.DataFrame:
    try:
        df = yf.download(ticker, period=period, interval=interval, progress=False, auto_adjust=True)
        return _normalize(df)
    except Exception:
        return pd.DataFrame()


@st.cache_data(ttl=600)
def fetch_all_news() -> list[dict]:
    items: list[dict] = []
    for feed in NEWS_FEEDS:
        try:
            parsed = feedparser.parse(feed["url"])
            for entry in parsed.entries[:12]:
                pp = entry.get("published_parsed")
                if pp:
                    dt_jst = datetime(*pp[:6], tzinfo=timezone.utc).astimezone(JST)
                    published_jst = dt_jst.strftime("%m/%d %H:%M")
                else:
                    published_jst = entry.get("published", "")
                items.append({
                    "title":         entry.get("title", ""),
                    "summary":       entry.get("summary", "")[:350],
                    "link":          entry.get("link", ""),
                    "published":     published_jst,
                    "source":        feed["name"],
                    "tag":           feed["tag"],
                })
        except Exception:
            pass
    return items


@st.cache_data(ttl=1800)
def fetch_calendar() -> list[dict]:
    """ForexFactory 今週の経済カレンダーを取得"""
    try:
        url = "https://nfs.faireconomy.media/ff_calendar_thisweek.json"
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=10) as resp:
            data = json.loads(resp.read())
        now = datetime.now(timezone.utc)
        result = []
        for item in data:
            try:
                dt_str = item.get("date", "")
                dt = datetime.fromisoformat(dt_str.replace("Z", "+00:00"))
                if dt >= now and item.get("impact") in ("High", "Medium"):
                    result.append({
                        "datetime": dt,
                        "title":    item.get("title", ""),
                        "country":  item.get("country", ""),
                        "impact":   item.get("impact", ""),
                        "forecast": item.get("forecast", "—"),
                        "previous": item.get("previous", "—"),
                    })
            except Exception:
                pass
        return sorted(result, key=lambda x: x["datetime"])
    except Exception:
        return []

# ────────────────────────────────────────────
# 翻訳
# ────────────────────────────────────────────

@st.cache_data(ttl=86400, show_spinner=False)
def translate_text(text: str) -> str:
    if not text or not _HAS_TRANSLATOR:
        return text
    try:
        return GoogleTranslator(source="auto", target="ja").translate(text[:4900]) or text
    except Exception:
        return text


def translate_item(item: dict) -> dict:
    return {
        **item,
        "title":   translate_text(item["title"]),
        "summary": translate_text(item["summary"]) if item["summary"] else "",
    }

# ────────────────────────────────────────────
# Claude AI による詳細ファンダメンタルズ分析
# ────────────────────────────────────────────

@st.cache_data(ttl=86400, show_spinner=False)
def analyze_with_claude(title: str, summary: str) -> str:
    if not _HAS_ANTHROPIC or not ANTHROPIC_API_KEY:
        return ""
    try:
        client = _anthropic_module.Anthropic(api_key=ANTHROPIC_API_KEY)
        message = client.messages.create(
            model="claude-opus-4-8",
            max_tokens=600,
            messages=[{"role": "user", "content": f"""あなたはプロのFXアナリストです。以下のニュースを分析し、為替市場への影響を日本語で解説してください。

ニュースタイトル: {title}
本文: {summary}

以下の観点で簡潔に分析してください：
**📌 影響通貨ペアと方向性**: 最も影響を受けるペアと強弱（↑強気 / ↓弱気 / → 中立）
**📊 ファンダメンタルズ根拠**: なぜその通貨が動くか（金融政策・経済指標・地政学など）
**⏰ 影響の時間軸**: 短期（数時間〜1日）か中期（数日〜数週間）か
**👁️ 次に注目すべき点**: トレーダーが注視すべき次のカタリスト（指標発表・会議・声明等）
**⚠️ リスク要因**: このシナリオが外れる可能性のある条件

全体で250〜350字程度でプロらしく簡潔に。箇条書きより文章を優先してください。"""}]
        )
        return message.content[0].text
    except Exception as e:
        return f"⚠️ 分析エラー: {e}"

# ────────────────────────────────────────────
# ニュース → 通貨インパクト分析
# ────────────────────────────────────────────

def analyze_impact(title: str, summary: str) -> list[tuple[str, str]]:
    """キーワードマッチングで通貨への影響を推定する。"""
    text = (title + " " + summary).lower()
    impacts: dict[str, str] = {}
    for pattern, currencies in IMPACT_RULES:
        if re.search(pattern, text):
            for currency, direction in currencies.items():
                if currency not in impacts:
                    impacts[currency] = direction
    return list(impacts.items())


def render_impact_badges(impacts: list[tuple[str, str]]) -> str:
    """インパクトをHTMLバッジとして返す。"""
    if not impacts:
        return ""
    badge_style = {
        "↑": "background:#1b5e20;color:#a5d6a7;padding:1px 7px;border-radius:4px;font-size:0.8em;margin:2px;display:inline-block;",
        "↓": "background:#b71c1c;color:#ef9a9a;padding:1px 7px;border-radius:4px;font-size:0.8em;margin:2px;display:inline-block;",
        "?": "background:#37474f;color:#b0bec5;padding:1px 7px;border-radius:4px;font-size:0.8em;margin:2px;display:inline-block;",
    }
    parts = []
    for currency, direction in impacts:
        style = badge_style.get(direction, badge_style["?"])
        parts.append(f'<span style="{style}">{currency} {direction}</span>')
    return " ".join(parts)

# ────────────────────────────────────────────
# テクニカル計算
# ────────────────────────────────────────────

def compute_indicators(df: pd.DataFrame) -> dict | None:
    if df.empty or len(df) < 20:
        return None
    close = df["Close"].squeeze()
    ma20 = close.rolling(20).mean()
    ma50 = close.rolling(50).mean() if len(close) >= 50 else None
    delta = close.diff()
    gain  = delta.clip(lower=0).rolling(14).mean()
    loss  = (-delta.clip(upper=0)).rolling(14).mean()
    rsi   = 100 - (100 / (1 + gain / loss.replace(0, np.nan)))
    return {
        "ma20": ma20, "ma50": ma50, "rsi": rsi,
        "v_ma20": float(ma20.iloc[-1]) if pd.notna(ma20.iloc[-1]) else None,
        "v_ma50": float(ma50.iloc[-1]) if ma50 is not None and pd.notna(ma50.iloc[-1]) else None,
        "v_rsi":  float(rsi.iloc[-1])  if pd.notna(rsi.iloc[-1])  else None,
    }


def get_signal(ind: dict | None) -> tuple[str, str]:
    if ind is None:
        return "neutral", "データ不足"
    rsi  = ind["v_rsi"]
    ma20 = ind["v_ma20"]
    ma50 = ind["v_ma50"]
    if rsi is None:
        return "neutral", "計算中"
    if rsi >= 70:
        return "sell", f"買われすぎ / RSI {rsi:.0f}"
    if rsi <= 30:
        return "buy",  f"売られすぎ / RSI {rsi:.0f}"
    if ma20 and ma50:
        return ("buy", f"上昇トレンド / RSI {rsi:.0f}") if ma20 > ma50 else ("sell", f"下降トレンド / RSI {rsi:.0f}")
    return "neutral", f"中立 / RSI {rsi:.0f}"

# ────────────────────────────────────────────
# チャート描画
# ────────────────────────────────────────────

def make_chart(df: pd.DataFrame, name: str, ind: dict | None) -> go.Figure:
    if df.empty:
        fig = go.Figure()
        fig.update_layout(template="plotly_dark", title=f"{name} — データなし", height=480)
        return fig

    fig = make_subplots(
        rows=2, cols=1, shared_xaxes=True,
        row_heights=[0.72, 0.28], vertical_spacing=0.04,
        subplot_titles=[name, "RSI (14)"],
    )
    fig.add_trace(go.Candlestick(
        x=df.index,
        open=df["Open"].squeeze(), high=df["High"].squeeze(),
        low=df["Low"].squeeze(),   close=df["Close"].squeeze(),
        increasing_line_color="#26a69a", decreasing_line_color="#ef5350",
        name=name, showlegend=False,
    ), row=1, col=1)

    if ind:
        fig.add_trace(go.Scatter(
            x=df.index, y=ind["ma20"], name="MA20",
            line=dict(color="#ffd54f", width=1.5),
        ), row=1, col=1)
        if ind["ma50"] is not None:
            fig.add_trace(go.Scatter(
                x=df.index, y=ind["ma50"], name="MA50",
                line=dict(color="#4fc3f7", width=1.5),
            ), row=1, col=1)
        fig.add_trace(go.Scatter(
            x=df.index, y=ind["rsi"], name="RSI",
            line=dict(color="#ba68c8", width=1.5), showlegend=False,
        ), row=2, col=1)
        fig.add_hline(y=70, line_dash="dash", line_color="#ef5350", line_width=0.8, row=2, col=1)
        fig.add_hline(y=30, line_dash="dash", line_color="#26a69a", line_width=0.8, row=2, col=1)
        fig.add_hrect(y0=70, y1=100, fillcolor="#ef5350", opacity=0.07, row=2, col=1)
        fig.add_hrect(y0=0,  y1=30,  fillcolor="#26a69a", opacity=0.07, row=2, col=1)

    fig.update_layout(
        template="plotly_dark", height=520,
        xaxis_rangeslider_visible=False,
        margin=dict(l=10, r=10, t=45, b=10),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    fig.update_yaxes(range=[0, 100], row=2, col=1)
    return fig

# ────────────────────────────────────────────
# UI
# ────────────────────────────────────────────

if _HAS_AUTOREFRESH:
    st_autorefresh(interval=60_000, key="auto_refresh")

# ヘッダー
h_left, h_right = st.columns([4, 1])
with h_left:
    st.title("💹 FX ダッシュボード")
with h_right:
    st.markdown(
        f"<div style='text-align:right;padding-top:1.4rem;color:#78909c;'>"
        f"🕐 {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</div>",
        unsafe_allow_html=True,
    )

# サイドバー
with st.sidebar:
    st.header("⚙️ 設定")
    chart_period = st.selectbox(
        "チャート期間", list(PERIOD_LABEL.keys()),
        index=1, format_func=lambda x: PERIOD_LABEL[x],
    )
    chart_interval = INTERVAL_MAP[chart_period]

    st.divider()
    st.header("📰 ニュース")
    keyword = st.text_input("キーワード", placeholder="例: Iran, Fed, 円, gold")
    st.caption("スペース区切りでOR検索")
    translate_news = st.toggle(
        "🇯🇵 日本語翻訳", value=True,
        disabled=not _HAS_TRANSLATOR,
        help="Google翻訳でニュースを日本語化します" if _HAS_TRANSLATOR else "deep-translatorが未インストールです",
    )

    _ai_disabled = not (_HAS_ANTHROPIC and bool(ANTHROPIC_API_KEY))
    _ai_help = (
        "Claude AIがプロアナリスト視点で各ニュースを詳細分析します（24時間キャッシュ）"
        if not _ai_disabled else
        "ANTHROPIC_API_KEY 環境変数を設定してください"
    )
    ai_analysis = st.toggle(
        "🤖 AI詳細分析 (Claude)", value=False,
        disabled=_ai_disabled,
        help=_ai_help,
    )

    st.divider()
    if st.button("🔄 強制更新", use_container_width=True):
        st.cache_data.clear()
        st.rerun()
    st.caption("価格: 30秒 / ニュース: 10分 / カレンダー: 30分")

# ── 価格カード ──
st.subheader("📊 リアルタイム価格")
pair_cache: dict[str, dict] = {}
price_cols = st.columns(len(PAIRS))

for i, (name, cfg) in enumerate(PAIRS.items()):
    price_info = fetch_price(cfg["ticker"])
    hist_df    = fetch_history(cfg["ticker"], chart_period, chart_interval)
    ind        = compute_indicators(hist_df)
    signal, reason = get_signal(ind)
    pair_cache[name] = {"price_info": price_info, "hist_df": hist_df,
                        "ind": ind, "signal": signal, "reason": reason, "cfg": cfg}
    with price_cols[i]:
        price   = price_info.get("price")
        chg_pct = price_info.get("change_pct", 0.0)
        if price:
            st.metric(name, f"{price:.{cfg['digits']}f}", f"{chg_pct:+.2f}%")
        else:
            st.metric(name, "取得中...")
        icon  = {"buy": "🟢", "sell": "🔴", "neutral": "⚪"}[signal]
        label = {"buy": "BUY", "sell": "SELL", "neutral": "中立"}[signal]
        st.caption(f"{icon} {label}　{reason}")

st.divider()

# ── 経済カレンダー ──
with st.expander("📅 今週の経済指標（高・中インパクト）", expanded=True):
    calendar = fetch_calendar()
    if not calendar:
        st.info("データを取得できませんでした。しばらく後に更新してください。")
    else:
        now_utc = datetime.now(timezone.utc)
        rows = []
        is_past_list: list[bool] = []
        for ev in calendar:
            dt_local = ev["datetime"].astimezone().replace(tzinfo=None)
            is_past  = ev["datetime"] < now_utc
            is_past_list.append(is_past)
            rows.append({
                "日時 (JST)": dt_local.strftime("%m/%d %H:%M"),
                "通貨":       ev["country"],
                "指標名":     translate_text(ev["title"]),
                "インパクト": IMPACT_LABEL.get(ev["impact"], ev["impact"]),
                "予想":       ev["forecast"] or "—",
                "前回":       ev["previous"] or "—",
            })

        df_cal = pd.DataFrame(rows)

        def _highlight(row):
            past  = is_past_list[row.name] if row.name < len(is_past_list) else False
            style = "color:#555555;" if past else ""
            color = {"🔴 高": "#3d1a1a", "🟡 中": "#3d2e0a"}.get(row["インパクト"], "")
            bg    = f"background-color:{color};" if color and not past else ""
            return [style + bg] * len(row)

        st.dataframe(
            df_cal.style.apply(_highlight, axis=1),
            use_container_width=True,
            hide_index=True,
            height=min(35 * len(rows) + 38, 320),
        )

st.divider()

# ── チャート / ニュース ──
chart_col, news_col = st.columns([3, 2])

with chart_col:
    st.subheader("📈 チャート")
    selected = st.selectbox("通貨ペアを選択", list(PAIRS.keys()))
    d   = pair_cache[selected]
    fig = make_chart(d["hist_df"], selected, d["ind"])
    st.plotly_chart(fig, use_container_width=True)

with news_col:
    st.subheader("📰 最新ニュース")
    all_news = fetch_all_news()

    if keyword.strip():
        kws = keyword.lower().split()
        all_news = [
            n for n in all_news
            if any(kw in (n["title"] + " " + n["summary"]).lower() for kw in kws)
        ]

    if not all_news:
        st.info("ニュースがありません。キーワードを変えてみてください。")
    else:
        st.caption(f"{len(all_news)} 件")
        for item in all_news[:30]:
            # 通貨インパクト分析（原文で行う）
            impacts = analyze_impact(item["title"], item["summary"])
            badges  = render_impact_badges(impacts)

            # 翻訳
            display     = translate_item(item) if translate_news else item
            short_title = display["title"][:68] + ("…" if len(display["title"]) > 68 else "")

            with st.expander(f"{item['tag']} {short_title}"):
                # インパクトバッジ
                if badges:
                    st.markdown(
                        f"<div style='margin-bottom:6px;'>💱 通貨への影響予測：{badges}</div>",
                        unsafe_allow_html=True,
                    )
                    st.caption(
                        "↑ 強含み見込み　↓ 弱含み見込み　? 結果次第　"
                        "※ルールベースの参考情報です"
                    )
                st.caption(f"**{item['source']}** | {item['published']}")
                if display["summary"]:
                    st.write(display["summary"])

                # AI詳細分析（Claude）
                if ai_analysis:
                    with st.spinner("AI分析中…"):
                        ai_text = analyze_with_claude(item["title"], item["summary"])
                    if ai_text:
                        st.markdown(
                            "<div style='margin-top:10px;padding:12px 16px;"
                            "background:#1a1f2e;border-left:3px solid #4fc3f7;"
                            "border-radius:4px;font-size:0.88em;line-height:1.65;'>"
                            f"<b style='color:#4fc3f7;'>🤖 Claude AI ファンダメンタルズ分析</b><br><br>"
                            f"{ai_text.replace(chr(10), '<br>')}</div>",
                            unsafe_allow_html=True,
                        )

                if item["link"]:
                    st.markdown(f"[🔗 原文を読む]({item['link']})")
