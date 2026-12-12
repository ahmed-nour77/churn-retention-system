"""
Customer Churn Intelligence - interactive dashboard (Plotly Dash).

Run from the project root (after src/cleaning.py, src/features.py and src/train.py):
    python dashboard/app.py
then open http://127.0.0.1:8050 in the browser.

Tabs
  Overview        KPIs, monthly churn trend, churn by contract / plan / segment / channel
  Segments        segment x contract heatmap, retention curves, churn by tenure, exit reasons
  At-risk         model predictions: high-risk customer list with reasons, download as CSV
  Model           model comparison and the features that drive predictions
The filter bar at the top applies to every tab.
"""
import sys
from pathlib import Path

import dash_bootstrap_components as dbc
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from dash import Dash, Input, Output, State, dcc, html

sys.path.insert(0, str(Path(__file__).resolve().parent))
import datastore as ds  # noqa: E402

DATA = ds.load()
CUST, USAGE, PREDS = DATA["customers"], DATA["usage"], DATA["predictions"]

BLUE, ORANGE, GRAY, INK2 = "#257de0", "#f47230", "#9c9c9c", "#666666"
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#6a4ce2"]
TIER_COLORS = {"High": "#d03b3b", "Medium": "#f2a600", "Low": "#2f9e44"}
FILTER_LABELS = {"customer_type": "Customer type", "region": "Region", "acquisition_channel": "Channel",
                 "contract_type": "Contract", "plan_type": "Plan"}


# ---------------------------------------------------------------- figure helpers
def style(fig, title, height=320):
    fig.update_layout(title=dict(text=title, x=0.01, font=dict(size=15)), template="plotly_white",
                      height=height, margin=dict(l=10, r=20, t=50, b=10),
                      font=dict(family="Segoe UI, Arial", size=12, color="#333"),
                      legend=dict(orientation="h", y=-0.15), hoverlabel=dict(bgcolor="white"))
    return fig


def empty(title, msg="No customers match the filters"):
    fig = go.Figure()
    fig.add_annotation(text=msg, showarrow=False, font=dict(size=14, color=INK2))
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    return style(fig, title)


def rate_bars(c, col, title):
    if c.empty:
        return empty(title)
    g = ds.churn_by(c, col)
    fig = go.Figure(go.Bar(
        x=g["rate"], y=g[col].astype(str), orientation="h", marker_color=BLUE,
        text=[f"{r:.0%}" for r in g["rate"]], textposition="outside",
        customdata=g[["customers", "churned"]],
        hovertemplate="%{y}<br>Churn rate %{x:.1%}<br>%{customdata[1]:,} of %{customdata[0]:,} customers<extra></extra>"))
    fig.add_vline(x=c["churned"].mean(), line_dash="dash", line_color=GRAY)
    fig.update_xaxes(tickformat=".0%", range=[0, min(1, g["rate"].max() * 1.25 + 0.02)])
    return style(fig, title, height=280)


def trend_fig(c):
    title = "Monthly churn rate"
    if c.empty:
        return empty(title)
    t = ds.monthly_trend(c, USAGE)
    x = pd.to_datetime(t["month"])
    fig = go.Figure(go.Scatter(
        x=x, y=t["rate"], mode="lines", line=dict(color=BLUE, width=2.5),
        customdata=t[["churned", "active"]],
        hovertemplate="%{x|%b %Y}<br>Churn rate %{y:.2%}<br>%{customdata[0]:,.0f} of %{customdata[1]:,.0f} active<extra></extra>"))
    for start, end, label in ds.EVENTS:
        fig.add_vrect(x0=start, x1=end, fillcolor=ORANGE, opacity=0.12, line_width=0,
                      annotation_text=label, annotation_position="top left")
    fig.update_yaxes(tickformat=".1%", rangemode="tozero")
    return style(fig, title + " (churned in month / active in month)", height=340)


# ---------------------------------------------------------------- layout pieces
def kpi_card(label, id_):
    return dbc.Card(dbc.CardBody([
        html.Div(label, className="text-muted small"),
        html.H3(id=id_, className="mb-0 fw-bold"),
    ]), className="shadow-sm h-100")


def graph(id_, height=320):
    # responsive=True + fixed height: graphs resize correctly when a hidden tab is opened
    return dcc.Graph(id=id_, config={"displayModeBar": False}, responsive=True,
                     style={"height": f"{height}px"})


filter_bar = dbc.Card(dbc.CardBody(dbc.Row([
    dbc.Col([html.Label(label, className="small text-muted"),
             dcc.Dropdown(id=f"f-{col}", multi=True, placeholder="All",
                          options=sorted(CUST[col].dropna().unique()))], md=True)
    for col, label in FILTER_LABELS.items()
])), className="mb-3 shadow-sm")

overview_tab = html.Div([
    dbc.Row([dbc.Col(kpi_card("Customers (all time)", "k-customers"), md=3),
             dbc.Col(kpi_card("Active customers", "k-active"), md=3),
             dbc.Col(kpi_card("Churned (all time)", "k-churned"), md=3),
             dbc.Col(kpi_card("Churn rate, last month", "k-last"), md=3)], className="g-3 mb-3"),
    dbc.Card(graph("g-trend", 340), className="mb-3 shadow-sm"),
    dbc.Row([dbc.Col(dbc.Card(graph("g-contract", 280), className="shadow-sm"), md=6),
             dbc.Col(dbc.Card(graph("g-plan", 280), className="shadow-sm"), md=6)], className="g-3 mb-3"),
    dbc.Row([dbc.Col(dbc.Card(graph("g-type", 280), className="shadow-sm"), md=6),
             dbc.Col(dbc.Card(graph("g-channel", 280), className="shadow-sm"), md=6)], className="g-3"),
], className="pt-3")

segments_tab = html.Div([
    dbc.Row([dbc.Col(dbc.Card(graph("g-heat"), className="shadow-sm"), md=6),
             dbc.Col(dbc.Card([
                 html.Div([html.Span("Compare retention by ", className="small text-muted me-2"),
                           dcc.Dropdown(id="km-by", clearable=False, value="contract_type",
                                        options=[{"label": v, "value": k} for k, v in FILTER_LABELS.items()],
                                        style={"width": "220px"})],
                          className="d-flex align-items-center px-3 pt-3"),
                 graph("g-km")], className="shadow-sm"), md=6)], className="g-3 mb-3"),
    dbc.Row([dbc.Col(dbc.Card(graph("g-tenure"), className="shadow-sm"), md=6),
             dbc.Col(dbc.Card(graph("g-reasons"), className="shadow-sm"), md=6)], className="g-3"),
], className="pt-3")

if PREDS is None:
    risk_tab = dbc.Alert("No predictions found. Run  python src/train.py  first, then restart the dashboard.",
                         color="warning", className="mt-3")
else:
    risk_tab = html.Div([
        dbc.Card(dbc.CardBody(dbc.Row([
            dbc.Col([html.Label("Risk tier", className="small text-muted"),
                     dcc.Checklist(id="r-tier", options=["High", "Medium", "Low"], value=["High"],
                                   inline=True, inputStyle={"margin-right": "4px", "margin-left": "10px"})], md=4),
            dbc.Col([html.Label("Minimum churn probability", className="small text-muted"),
                     dcc.Slider(id="r-min", min=0, max=0.8, step=0.05, value=0,
                                marks={v / 10: f"{v * 10}%" for v in range(0, 9, 2)})], md=5),
            dbc.Col(dbc.Button("Download list (CSV)", id="r-download-btn", color="primary",
                               className="mt-3 w-100"), md=3),
        ])), className="mb-3 shadow-sm"),
        dcc.Download(id="r-download"),
        dbc.Row([dbc.Col(kpi_card("Customers in this list", "r-count"), md=4),
                 dbc.Col(kpi_card("Monthly revenue at risk", "r-mrr"), md=4),
                 dbc.Col(kpi_card("Average churn probability", "r-avg"), md=4)], className="g-3 mb-3"),
        dbc.Row([
            dbc.Col(dbc.Card([html.H6("Customers to contact first (top 100)", className="fw-bold px-3 pt-3"),
                              html.Div(id="r-table", style={"maxHeight": "520px", "overflowY": "auto"},
                                       className="px-3 pb-2")], className="shadow-sm"), md=8),
            dbc.Col(dbc.Card(graph("r-hist", 560), className="shadow-sm"), md=4),
        ], className="g-3"),
        html.P("Tiers: High = riskiest 10% of active customers, Medium = next 20%, Low = the rest. "
               "Reasons are simple flags from the customer's recent data to guide the conversation.",
               className="small text-muted mt-2"),
    ], className="pt-3")


def model_tab():
    parts = []
    comp = DATA["comparison"]
    if comp is not None:
        cols = [c for c in ["model", "valid_pr_auc", "test_pr_auc", "test_roc_auc", "test_recall_top10",
                            "test_lift_top10", "test_recall", "test_precision"] if c in comp.columns]
        t = comp[cols].copy()
        for c in cols[1:]:
            t[c] = t[c].map(lambda v: f"{v:.0%}" if "recall" in c or "precision" in c else f"{v:.3f}")
        t.columns = [c.replace("_", " ") for c in cols]
        parts.append(dbc.Card(dbc.CardBody([
            html.H6("Model comparison (chosen on validation PR-AUC; test = out-of-time period)", className="fw-bold"),
            dbc.Table.from_dataframe(t, striped=True, hover=True, size="sm", className="mb-0")]),
            className="shadow-sm mb-3"))
    imp = DATA["importance"]
    if imp is not None:
        top = imp.head(15).iloc[::-1]
        fig = go.Figure(go.Bar(x=top["importance"], y=top["feature"], orientation="h", marker_color=BLUE,
                               hovertemplate="%{y}: %{x:.4f}<extra></extra>"))
        parts.append(dbc.Card(graph_static(style(fig, "What drives the predictions (permutation importance)", 460)),
                              className="shadow-sm mb-3"))
    else:
        parts.append(dbc.Alert("Run notebooks/03_modeling.ipynb to create outputs/feature_importance.csv.",
                               color="info"))
    parts.append(dbc.Card(dbc.CardBody([
        html.H6("How to read the model", className="fw-bold"),
        html.Ul([
            html.Li("The model estimates the probability that an active customer cancels in the next 90 days."),
            html.Li("It was trained on quarterly snapshots of past customers and tested on a later period it never saw."),
            html.Li("Contacting the top 10% riskiest customers reaches almost 8 in 10 upcoming churners, about 8x more than a random 10%."),
            html.Li("Churners usually disengage 3-5 months before cancelling, which is what the model detects and what gives the retention team time to act."),
        ], className="mb-0")]), className="shadow-sm"))
    return html.Div(parts, className="pt-3")


def graph_static(fig, height=460):
    return dcc.Graph(figure=fig, config={"displayModeBar": False}, responsive=True,
                     style={"height": f"{height}px"})


app = Dash(__name__, external_stylesheets=[dbc.themes.FLATLY], title="Churn Intelligence")
model_name = ""
if DATA["comparison"] is not None:
    model_name = f" | Model: {DATA['comparison'].iloc[0]['model']}"

app.layout = dbc.Container([
    html.Div([
        html.H2("Customer Churn Intelligence", className="fw-bold mb-0"),
        html.Div(f"Subscription data Jan 2021 - Dec 2025 | {len(CUST):,} customers{model_name}",
                 className="text-muted"),
    ], className="my-3"),
    filter_bar,
    dbc.Tabs([
        dbc.Tab(overview_tab, label="Overview"),
        dbc.Tab(segments_tab, label="Segments & retention"),
        dbc.Tab(risk_tab, label="At-risk customers"),
        dbc.Tab(model_tab(), label="Model"),
    ]),
    html.Div(className="mb-5"),
], fluid=True, style={"maxWidth": "1400px"})

FILTER_INPUTS = [Input(f"f-{col}", "value") for col in FILTER_LABELS]


def filters_from(values):
    return dict(zip(FILTER_LABELS, values))


# ---------------------------------------------------------------- callbacks
@app.callback(
    Output("k-customers", "children"), Output("k-active", "children"), Output("k-churned", "children"),
    Output("k-last", "children"), Output("g-trend", "figure"), Output("g-contract", "figure"),
    Output("g-plan", "figure"), Output("g-type", "figure"), Output("g-channel", "figure"),
    *FILTER_INPUTS)
def update_overview(*values):
    c = ds.apply_filters(CUST, filters_from(values))
    if c.empty:
        figs = [empty(t) for t in ["Monthly churn rate", "By contract", "By plan", "By customer type", "By channel"]]
        return "0", "0", "0", "-", *figs
    k = ds.kpis(c, USAGE)
    return (f"{k['customers']:,}", f"{k['active']:,}",
            f"{k['churned']:,} ({k['churn_rate']:.0%})",
            f"{k['last_month_rate']:.1%}  ({pd.Period(k['last_month']).strftime('%b %Y')})",
            trend_fig(c),
            rate_bars(c, "contract_type", "Churn rate by contract type"),
            rate_bars(c, "plan_type", "Churn rate by plan"),
            rate_bars(c, "customer_type", "Churn rate by customer type"),
            rate_bars(c, "acquisition_channel", "Churn rate by acquisition channel"))


@app.callback(
    Output("g-heat", "figure"), Output("g-km", "figure"), Output("g-tenure", "figure"),
    Output("g-reasons", "figure"), Input("km-by", "value"), *FILTER_INPUTS)
def update_segments(km_by, *values):
    c = ds.apply_filters(CUST, filters_from(values))
    titles = ["Churn rate: customer type x contract", "Retention curve (share still subscribed)",
              "Churn rate by tenure (months)", "Why customers left (exit survey)"]
    if c.empty:
        return [empty(t) for t in titles]

    h = ds.heatmap(c)
    heat = go.Figure(go.Heatmap(
        z=h.values, x=h.columns, y=h.index, zmin=0, zmax=1,
        colorscale=[[0, "#eaf3fe"], [0.5, "#519ced"], [1, "#0e3d7e"]],
        text=[[f"{v:.0%}" for v in row] for row in h.values], texttemplate="%{text}",
        hovertemplate="%{y} / %{x}: %{z:.1%}<extra></extra>", showscale=False))

    km = ds.kaplan_meier(c, km_by)
    km_fig = px.line(km, x="month", y="retained", color="group", line_shape="hv",
                     color_discrete_sequence=SERIES)
    km_fig.update_yaxes(tickformat=".0%", range=[0, 1.02], title=None)
    km_fig.update_xaxes(title="Months since signup")
    km_fig.update_layout(legend_title_text="")

    tb = ds.tenure_buckets(c)
    ten = go.Figure(go.Bar(x=tb["tenure"].astype(str), y=tb["rate"], marker_color=BLUE,
                           text=[f"{r:.0%}" for r in tb["rate"]], textposition="outside",
                           customdata=tb["customers"],
                           hovertemplate="%{x} months<br>Churn rate %{y:.1%}<br>%{customdata:,} customers<extra></extra>"))
    ten.update_yaxes(tickformat=".0%", range=[0, 1])

    r = ds.reasons(c).iloc[::-1]
    rea = go.Figure(go.Bar(x=r["customers"], y=r["reason"], orientation="h", marker_color=BLUE,
                           hovertemplate="%{y}: %{x:,} customers<extra></extra>"))
    return (style(heat, titles[0]), style(km_fig, titles[1]), style(ten, titles[2]), style(rea, titles[3]))


def risk_list(tiers, min_p, values):
    p = ds.apply_filters(PREDS, filters_from(values))
    p = p[p["risk_tier"].isin(tiers or []) & (p["churn_probability"] >= (min_p or 0))]
    return p


if PREDS is not None:
    @app.callback(
        Output("r-count", "children"), Output("r-mrr", "children"), Output("r-avg", "children"),
        Output("r-table", "children"), Output("r-hist", "figure"),
        Input("r-tier", "value"), Input("r-min", "value"), *FILTER_INPUTS)
    def update_risk(tiers, min_p, *values):
        p = risk_list(tiers, min_p, values)
        everyone = ds.apply_filters(PREDS, filters_from(values))
        hist = px.histogram(everyone, x="churn_probability", color="risk_tier", nbins=40,
                            color_discrete_map=TIER_COLORS, category_orders={"risk_tier": ["High", "Medium", "Low"]})
        hist.update_layout(bargap=0.05, legend_title_text="", yaxis_title="Customers")
        hist.update_xaxes(tickformat=".0%", title="Predicted churn probability")
        hist = style(hist, "Risk distribution (active customers)", height=560)
        if p.empty:
            return "0", "$0", "-", dbc.Alert("No customers match.", color="light"), hist

        table = p.head(100)[["customer_id", "full_name", "risk_tier", "churn_probability", "plan_type",
                             "contract_type", "tenure_months", "monthly_price", "reasons"]].copy()
        table["churn_probability"] = table["churn_probability"].map("{:.0%}".format)
        table["tenure_months"] = table["tenure_months"].round(1)
        table["monthly_price"] = table["monthly_price"].map("${:.2f}".format)
        table.columns = ["ID", "Name", "Tier", "Churn prob.", "Plan", "Contract", "Tenure (mo)", "Price", "Main reasons"]
        return (f"{len(p):,}", f"${p['monthly_price'].sum():,.0f}", f"{p['churn_probability'].mean():.0%}",
                dbc.Table.from_dataframe(table, striped=True, hover=True, size="sm", className="mb-0 small"),
                hist)

    @app.callback(Output("r-download", "data"), Input("r-download-btn", "n_clicks"),
                  State("r-tier", "value"), State("r-min", "value"),
                  *[State(f"f-{col}", "value") for col in FILTER_LABELS], prevent_initial_call=True)
    def download(_, tiers, min_p, *values):
        p = risk_list(tiers, min_p, values).drop(columns=["snapshot_date"], errors="ignore")
        return dcc.send_data_frame(p.to_csv, "at_risk_customers.csv", index=False)


if __name__ == "__main__":
    print("Dashboard running at http://127.0.0.1:8050  (press Ctrl+C to stop)")
    app.run(debug=False, port=8050)
