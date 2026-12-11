"""
ui.py
-----
Look-and-feel helpers for the Streamlit app: the CSS theme (purple-blue gradient),
small HTML building blocks (hero, cards, SMS bubble, verdict banner) and Altair chart
builders. Keeping them here keeps app.py short and avoids repeating styling code.

All charts are drawn from real project outputs (reports/*.csv, reports/*.json or the
dataset itself) - nothing is typed in by hand.
"""
import html

import altair as alt
import pandas as pd

# ---------- design tokens ----------
INK = "#1C1A3A"          # main text
MUTED = "#5E5B7A"        # secondary text
VIOLET = "#6D3AE8"
BLUE = "#2F6BFF"
SURFACE = "#F6F5FC"
LINE = "#E6E3F5"
HAM = "#257DE0"          # same class colours as the report charts
SPAM = "#F47230"
MODEL_COLORS = {"Multinomial Naive Bayes": "#257DE0", "Logistic Regression": "#F47230", "Linear SVM": "#00B894"}
FONT = "Plus Jakarta Sans"
CHART_FONT = "'Plus Jakarta Sans', 'Segoe UI', Arial, sans-serif"

CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"], .stMarkdown, .stText, button, input, textarea, select {{
  font-family: '{FONT}', 'Segoe UI', system-ui, sans-serif;
}}
.stApp {{ background: {SURFACE}; color: {INK}; }}
.block-container {{ padding-top: 2rem; max-width: 1180px; }}
h1, h2, h3 {{ color: {INK}; letter-spacing: -0.01em; }}
h1 {{ font-weight: 800; }}
h2, h3 {{ font-weight: 700; }}

/* ----- sidebar ----- */
[data-testid="stSidebar"] {{ background: linear-gradient(170deg, #2A1470 0%, #3B2DB8 55%, #2F6BFF 100%); }}
[data-testid="stSidebar"] * {{ color: #F2F0FF !important; }}
[data-testid="stSidebar"] [role="radiogroup"] label {{
  padding: 0.55rem 0.8rem; border-radius: 12px; margin-bottom: 4px; transition: background .15s;
}}
[data-testid="stSidebar"] [role="radiogroup"] label:hover {{ background: rgba(255,255,255,0.10); }}
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {{ background: rgba(255,255,255,0.20); font-weight: 700; }}
[data-testid="stSidebar"] [role="radiogroup"] label > div:first-child {{ display: none; }}
.side-brand {{ font-size: 1.25rem; font-weight: 800; line-height: 1.25; margin: 0.2rem 0 1.2rem; }}
.side-brand span {{ display:block; font-size: 0.82rem; font-weight: 500; opacity: .8; margin-top: .25rem; }}
.side-box {{ background: rgba(255,255,255,0.12); border-radius: 14px; padding: .8rem .9rem; font-size: .85rem; line-height: 1.45; }}

/* ----- buttons, inputs, uploader ----- */
.stButton > button, .stDownloadButton > button {{
  border-radius: 999px; padding: 0.5rem 1.3rem; font-weight: 600; border: 1px solid {LINE};
}}
.stButton > button[kind="primary"], .stDownloadButton > button[kind="primary"] {{
  background: linear-gradient(100deg, {VIOLET}, {BLUE}); border: none; color: white;
}}
.stButton > button[kind="primary"]:hover {{ filter: brightness(1.08); }}
.stTextArea textarea {{ border-radius: 16px; font-size: 1rem; }}
[data-testid="stFileUploaderDropzone"] {{ border-radius: 18px; border: 2px dashed #B9AEF2; background: #FBFAFF; }}
[data-testid="stExpander"] {{ border-radius: 16px; background: white; }}
[data-testid="stDataFrame"] {{ border-radius: 14px; overflow: hidden; }}
.stTabs [data-baseweb="tab-list"] {{ gap: 6px; }}
.stTabs [data-baseweb="tab"] {{ border-radius: 999px; padding: 0.35rem 1rem; background: white; border: 1px solid {LINE}; }}
.stTabs [aria-selected="true"] {{ background: {INK}; color: white !important; }}
.stTabs [data-baseweb="tab-highlight"], .stTabs [data-baseweb="tab-border"] {{ display: none; }}
[data-testid="stAlert"] {{ border-radius: 14px; }}

/* ----- hero ----- */
.hero {{ background: linear-gradient(120deg, #4A1FC9 0%, #3D4FE0 52%, #2F86FF 100%); border-radius: 26px;
  padding: 2.4rem 2.4rem; color: white; display: grid; grid-template-columns: 1.25fr 1fr; gap: 2rem; align-items: center; }}
.hero h1 {{ color: white; font-size: 2.6rem; line-height: 1.08; margin: 0 0 .8rem; }}
.hero p {{ color: #E7E4FF; font-size: 1.05rem; line-height: 1.6; max-width: 34rem; margin: 0; }}
.phone {{ background: rgba(255,255,255,0.12); border: 1px solid rgba(255,255,255,0.25); border-radius: 24px; padding: 1rem; }}
.phone .bubble {{ background: white; color: {INK}; }}
@media (max-width: 800px) {{ .hero {{ grid-template-columns: 1fr; padding: 1.6rem; }} .hero h1 {{ font-size: 2rem; }} }}

/* ----- SMS bubble + verdict tag ----- */
.bubble {{ background: white; border: 1px solid {LINE}; border-radius: 20px 20px 20px 6px; padding: .8rem 1rem;
  font-size: .97rem; line-height: 1.5; color: {INK}; margin-bottom: .55rem; word-wrap: break-word; }}
.tag {{ display:inline-block; border-radius: 999px; padding: .15rem .65rem; font-size: .78rem; font-weight: 700; color: white; margin-top: .45rem; }}
.tag.spam {{ background: {SPAM}; }} .tag.ham {{ background: {HAM}; }}

/* ----- verdict banner ----- */
.verdict {{ border-radius: 20px; padding: 1.3rem 1.5rem; color: white; margin: .6rem 0 1rem; }}
.verdict.spam {{ background: linear-gradient(110deg, #E2412F, {SPAM}); }}
.verdict.ham  {{ background: linear-gradient(110deg, #1F5FD6, #13A3B8); }}
.verdict .big {{ font-size: 1.6rem; font-weight: 800; }}
.verdict .small {{ font-size: 1rem; opacity: .95; margin-top: .2rem; }}

/* ----- cards ----- */
.card {{ background: white; border: 1px solid {LINE}; border-radius: 20px; padding: 1.1rem 1.2rem; height: 100%; }}
.card h4 {{ margin: 0 0 .35rem; font-size: 1.02rem; color: {INK}; }}
.card p {{ margin: 0; color: {MUTED}; font-size: .92rem; line-height: 1.55; }}
.stat {{ border-radius: 20px; padding: 1rem 1.2rem; color: {INK}; height: 100%; }}
.stat .v {{ font-size: 1.85rem; font-weight: 800; line-height: 1.1; font-variant-numeric: tabular-nums; }}
.stat .l {{ font-size: .86rem; color: {MUTED}; margin-top: .25rem; }}
.t-violet {{ background: #EEE8FF; }} .t-blue {{ background: #E5EDFF; }} .t-orange {{ background: #FFEADF; }}
.t-teal {{ background: #DDF5EF; }} .t-pink {{ background: #FCE4F0; }} .t-white {{ background: white; border: 1px solid {LINE}; }}
.section-intro {{ color: {MUTED}; font-size: 1rem; max-width: 46rem; margin: -.4rem 0 1.2rem; line-height: 1.6; }}
.footnote {{ color: {MUTED}; font-size: .82rem; }}
</style>
"""


def esc(text):
    return html.escape(str(text))


def hero(title, text, side_html):
    return (f'<div class="hero"><div><h1>{esc(title)}</h1><p>{esc(text)}</p></div>'
            f'<div class="phone">{side_html}</div></div>')


def bubble(message, label=None, note=""):
    tag = f'<div><span class="tag {label.lower()}">{esc(label)}{esc(note)}</span></div>' if label else ""
    return f'<div class="bubble">{esc(message)}{tag}</div>'


def stat(value, label, tint="t-violet"):
    return f'<div class="stat {tint}"><div class="v">{esc(value)}</div><div class="l">{esc(label)}</div></div>'


def card(title, text, tint=""):
    return f'<div class="card {tint}"><h4>{esc(title)}</h4><p>{text}</p></div>'


def verdict(label):
    if label == "Spam":
        return ('<div class="verdict spam"><div class="big">🚨 SPAM DETECTED</div>'
                '<div class="small">This message may be unwanted or fraudulent.</div></div>')
    return ('<div class="verdict ham"><div class="big">✅ HAM DETECTED</div>'
            '<div class="small">This message appears to be a normal SMS.</div></div>')


# ---------- Altair charts ----------
def _style(chart, height=300):
    return (chart.properties(height=height, padding={"top": 10, "left": 5, "right": 5, "bottom": 5})
            .configure(font=CHART_FONT)
            .configure_view(strokeWidth=0)
            .configure_axis(labelColor=MUTED, titleColor=MUTED, gridColor="#ECEAF5", domain=False, tickColor="#ECEAF5",
                            labelFontSize=12, titleFontSize=12, titleFontWeight=500)
            .configure_legend(labelColor=INK, titleColor=MUTED, orient="bottom", labelFontSize=12)
            .configure_title(color=INK, fontSize=14, fontWeight=600, anchor="start"))


def class_bar(df, title, height=260):
    """df: columns Class, Messages, Stage (optional)."""
    color = alt.Color("Class:N", scale=alt.Scale(domain=["Ham", "Spam"], range=[HAM, SPAM]), legend=None)
    if "Stage" in df.columns:
        base = alt.Chart(df, title=title).encode(
            x=alt.X("Stage:N", title=None, sort=list(dict.fromkeys(df["Stage"])), axis=alt.Axis(labelAngle=0, labelLimit=200)),
            xOffset=alt.XOffset("Class:N"), y=alt.Y("Messages:Q", title="Messages"),
            color=alt.Color("Class:N", scale=alt.Scale(domain=["Ham", "Spam"], range=[HAM, SPAM]), title=None),
            tooltip=["Stage", "Class", alt.Tooltip("Messages:Q", format=",")])
        bars = base.mark_bar(cornerRadiusTopLeft=6, cornerRadiusTopRight=6)
        labels = base.mark_text(dy=-8, color=INK, fontSize=12).encode(text=alt.Text("Messages:Q", format=","))
        return _style(alt.layer(bars, labels), height)
    base = alt.Chart(df, title=title).encode(
        x=alt.X("Class:N", title=None, axis=alt.Axis(labelAngle=0)), y=alt.Y("Messages:Q", title="Messages"),
        color=color, tooltip=["Class", alt.Tooltip("Messages:Q", format=",")])
    return _style(base.mark_bar(cornerRadiusTopLeft=8, cornerRadiusTopRight=8, size=70)
                  + base.mark_text(dy=-9, color=INK, fontSize=13, fontWeight=600).encode(text=alt.Text("Messages:Q", format=",")), height)


def donut(df, title, height=260, legend_orient="right"):
    """df: columns Class, Messages. Percentages are written in the legend so nothing is cut off."""
    total = df["Messages"].sum()
    df = df.assign(Percent=(df["Messages"] / total * 100).round(2))
    df["Legend"] = df["Class"] + " · " + df["Percent"].map(lambda v: f"{v:.1f}%") + " (" + df["Messages"].map(lambda v: f"{v:,}") + ")"
    colors = [HAM if c == "Ham" else SPAM for c in df["Class"]]
    chart = alt.Chart(df, title=title).mark_arc(innerRadius=62, outerRadius=100, stroke="white", strokeWidth=3).encode(
        theta=alt.Theta("Messages:Q", stack=True),
        color=alt.Color("Legend:N", scale=alt.Scale(domain=list(df["Legend"]), range=colors), title=None,
                        legend=alt.Legend(orient=legend_orient, direction="vertical", labelFontSize=13, symbolSize=180)),
        tooltip=["Class", alt.Tooltip("Messages:Q", format=","), alt.Tooltip("Percent:Q", format=".2f", title="%")])
    return _style(chart, height)


def length_histogram(df, height=300):
    """df: columns Class, Length (characters). Shows messages up to 300 characters."""
    data = df[df["Length"] <= 300]
    return _style(alt.Chart(data, title="Message length distribution (characters, ≤ 300 shown)").mark_bar(opacity=0.75).encode(
        x=alt.X("Length:Q", bin=alt.Bin(step=6), title="Message length (characters)"),
        y=alt.Y("count():Q", stack=None, title="Messages"),
        color=alt.Color("Class:N", scale=alt.Scale(domain=["Ham", "Spam"], range=[HAM, SPAM]), title=None),
        tooltip=["Class", alt.Tooltip("count():Q", title="Messages")]), height)


def length_box(df, height=200):
    return _style(alt.Chart(df, title="Length by class (box = middle 50%, line = median)").mark_boxplot(
        extent="min-max", size=34, median={"color": "white"}).encode(
        x=alt.X("Length:Q", title="Message length (characters)", scale=alt.Scale(type="sqrt")),
        y=alt.Y("Class:N", title=None),
        color=alt.Color("Class:N", scale=alt.Scale(domain=["Ham", "Spam"], range=[HAM, SPAM]), legend=None)), height)


def top_words(df, label, height=500):
    color = SPAM if label == "spam" else HAM
    base = alt.Chart(df, title=f"Top {len(df)} words in {label} messages").encode(
        y=alt.Y("word:N", sort="-x", title=None, axis=alt.Axis(labelOverlap=False, labelFontSize=12)),
        x=alt.X("count:Q", title="Occurrences"),
        tooltip=["word", "count"])
    return _style(base.mark_bar(color=color, cornerRadiusTopRight=5, cornerRadiusBottomRight=5)
                  + base.mark_text(align="left", dx=4, color=MUTED, fontSize=11).encode(text="count:Q"), height)


def clue_chart(clues, height=280):
    long = clues.melt(id_vars="clue", value_vars=["ham_pct", "spam_pct"], var_name="Class", value_name="Percent")
    long["Class"] = long["Class"].map({"ham_pct": "Ham", "spam_pct": "Spam"})
    long["clue"] = long["clue"].str.replace("Contains ", "", regex=False)
    base = alt.Chart(long, title="% of messages containing each clue").encode(
        y=alt.Y("clue:N", title=None, sort=list(long["clue"].unique())), yOffset="Class:N",
        x=alt.X("Percent:Q", title="% of messages in the class", scale=alt.Scale(domain=[0, 105])),
        color=alt.Color("Class:N", scale=alt.Scale(domain=["Ham", "Spam"], range=[HAM, SPAM]), title=None),
        tooltip=["clue", "Class", alt.Tooltip("Percent:Q", format=".1f")])
    return _style(base.mark_bar(cornerRadiusTopRight=4, cornerRadiusBottomRight=4)
                  + base.mark_text(align="left", dx=3, fontSize=11, color=MUTED).encode(text=alt.Text("Percent:Q", format=".1f")), height)


def metric_bars(comparison, metrics, height=340, zoom=True):
    long = comparison.melt(id_vars="Model", value_vars=metrics, var_name="Metric", value_name="Value")
    long["Percent"] = (long["Value"] * 100).round(2)
    low = max(0, float(long["Percent"].min()) - 3) if zoom else 0
    base = alt.Chart(long).encode(
        x=alt.X("Metric:N", sort=metrics, title=None, axis=alt.Axis(labelAngle=0)), xOffset=alt.XOffset("Model:N", sort=list(MODEL_COLORS)),
        y=alt.Y("Percent:Q", title=f"% (axis starts at {low:.0f})" if zoom else "%", scale=alt.Scale(domain=[low, 100], clamp=True)),
        y2=alt.datum(low),
        color=alt.Color("Model:N", scale=alt.Scale(domain=list(MODEL_COLORS), range=list(MODEL_COLORS.values())), title=None),
        tooltip=["Model", "Metric", alt.Tooltip("Percent:Q", format=".2f", title="%")])
    return _style(base.mark_bar(cornerRadiusTopLeft=5, cornerRadiusTopRight=5, clip=True)
                  + base.mark_text(dy=-7, fontSize=10, color=INK).encode(text=alt.Text("Percent:Q", format=".2f")), height)


def single_metric(comparison, metric, height=260):
    df = comparison[["Model", metric]].assign(Percent=lambda d: (d[metric] * 100).round(2))
    low = max(0, float(df["Percent"].min()) - 3)
    base = alt.Chart(df, title=f"{metric} (axis starts at {low:.0f}%)").encode(
        x=alt.X("Model:N", sort=list(MODEL_COLORS), title=None, axis=alt.Axis(labelAngle=0)),
        y=alt.Y("Percent:Q", title="%", scale=alt.Scale(domain=[low, 100], clamp=True)), y2=alt.datum(low),
        color=alt.Color("Model:N", scale=alt.Scale(domain=list(MODEL_COLORS), range=list(MODEL_COLORS.values())), legend=None),
        tooltip=["Model", alt.Tooltip("Percent:Q", format=".2f")])
    return _style(base.mark_bar(cornerRadiusTopLeft=6, cornerRadiusTopRight=6, size=56, clip=True)
                  + base.mark_text(dy=-8, fontSize=12, fontWeight=600, color=INK).encode(text=alt.Text("Percent:Q", format=".2f")), height)


def error_bars(comparison, height=240):
    long = comparison.melt(id_vars="Model", value_vars=["FP", "FN"], var_name="Error", value_name="Messages")
    long["Error"] = long["Error"].map({"FP": "False positives (real SMS blocked)", "FN": "False negatives (spam missed)"})
    base = alt.Chart(long, title="Mistakes on the test set").encode(
        y=alt.Y("Model:N", sort=list(MODEL_COLORS), title=None), x=alt.X("Messages:Q", title="Messages"),
        yOffset="Error:N",
        color=alt.Color("Error:N", scale=alt.Scale(range=["#E2412F", "#8B7FD6"]), title=None),
        tooltip=["Model", "Error", "Messages"])
    return _style(base.mark_bar(cornerRadiusTopRight=4, cornerRadiusBottomRight=4)
                  + base.mark_text(align="left", dx=4, fontSize=11, color=INK).encode(text="Messages:Q"), height)


def confusion(row, height=230):
    df = pd.DataFrame([
        {"Actual": "Ham", "Predicted": "Ham", "n": row["TN"], "what": "Correct ham"},
        {"Actual": "Ham", "Predicted": "Spam", "n": row["FP"], "what": "False positive"},
        {"Actual": "Spam", "Predicted": "Ham", "n": row["FN"], "what": "False negative"},
        {"Actual": "Spam", "Predicted": "Spam", "n": row["TP"], "what": "Correct spam"},
    ])
    base = alt.Chart(df, title=row["Model"]).encode(
        x=alt.X("Predicted:N", sort=["Ham", "Spam"], axis=alt.Axis(orient="bottom", labelAngle=0)),
        y=alt.Y("Actual:N", sort=["Ham", "Spam"]), tooltip=["Actual", "Predicted", "n", "what"])
    rect = base.mark_rect(cornerRadius=8, stroke="white", strokeWidth=4).encode(
        color=alt.Color("n:Q", scale=alt.Scale(type="log", range=["#EEE8FF", "#4A1FC9"]), legend=None))
    text = base.mark_text(fontSize=18, fontWeight=700).encode(
        text="n:Q", color=alt.condition("datum.n > 100", alt.value("white"), alt.value(INK)))
    return _style(rect + text, height)


def time_bars(comparison, column, title, height=200):
    base = alt.Chart(comparison, title=title).encode(
        y=alt.Y("Model:N", sort=list(MODEL_COLORS), title=None), x=alt.X(f"{column}:Q", title=None),
        color=alt.Color("Model:N", scale=alt.Scale(domain=list(MODEL_COLORS), range=list(MODEL_COLORS.values())), legend=None),
        tooltip=["Model", alt.Tooltip(f"{column}:Q", format=".3f")])
    return _style(base.mark_bar(cornerRadiusTopRight=6, cornerRadiusBottomRight=6, size=26)
                  + base.mark_text(align="left", dx=4, fontSize=11, color=INK).encode(text=alt.Text(f"{column}:Q", format=".3f")), height)


def robustness_chart(robust, metrics, height=300):
    rows = []
    for _, r in robust.iterrows():
        for m in metrics:
            rows.append({"Model": r["Model"], "Metric": m, "Mean": r[f"{m} mean"] * 100, "Std": r[f"{m} std"] * 100})
    df = pd.DataFrame(rows)
    df["Low"], df["High"] = df["Mean"] - df["Std"], df["Mean"] + df["Std"]
    base = alt.Chart(df, title="Mean ± standard deviation over 10 random splits").encode(
        x=alt.X("Metric:N", sort=metrics, title=None, axis=alt.Axis(labelAngle=0)), xOffset=alt.XOffset("Model:N", sort=list(MODEL_COLORS)),
        color=alt.Color("Model:N", scale=alt.Scale(domain=list(MODEL_COLORS), range=list(MODEL_COLORS.values())), title=None))
    rule = base.mark_rule(strokeWidth=2).encode(y=alt.Y("Low:Q", title="%", scale=alt.Scale(zero=False)), y2="High:Q")
    point = base.mark_point(filled=True, size=90).encode(y="Mean:Q", tooltip=["Model", "Metric",
        alt.Tooltip("Mean:Q", format=".2f"), alt.Tooltip("Std:Q", format=".2f")])
    return _style(rule + point, height)


def bulk_split(summary, height=200):
    df = pd.DataFrame({"Class": ["Ham", "Spam"], "Messages": [summary["ham"], summary["spam"]]})
    return donut(df, "Predicted spam vs ham", height, legend_orient="bottom")
