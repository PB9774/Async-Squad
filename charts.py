"""Create requested charts from the reviewed figures in metrics.csv."""
import re

import pandas as pd
import plotly.express as px


def wants_chart(question):
    return bool(re.search(r"\b(?:charts?|graphs?|bargraphs?|plots?|plotting|visuali[sz](?:e|ation)|pie|donut|doughnut)\b", question, re.I))


def requested_chart(question, data, reports):
    text = question.casefold()
    kinds = [k for k, pattern in {"bar":r"\bbar(?:graph)?s?\b", "pie":r"\bpie\b",
             "donut":r"\b(?:donut|doughnut)\b", "line":r"\bline\b", "scatter":r"\bscatter\b"}.items()
             if re.search(pattern, text)]
    if len(kinds) > 1:
        raise ValueError("Choose one chart type per question.")
    kind = kinds[0] if kinds else "bar"
    growth = bool(re.search(r"\bgrowth\b|year.over.year|\byoy\b", text))
    named = []
    for path in reports:
        aliases = [path.stem.casefold()]
        aliases += {"tcs":["tata consultancy services"], "hcltech":["hcl technologies","hcl tech"]}.get(aliases[0], [])
        for alias in aliases:
            pattern = r"\b" + re.escape(alias) + r"\b"
            if re.search(pattern, text):
                named.append(path)
                text = re.sub(pattern, " ", text)
                break
    from ingest import fingerprint
    selected = {fingerprint(p) for p in named or reports}
    rows = data[data.sha256.isin(selected)].copy()
    if len(rows) != len(selected) or rows.empty:
        raise ValueError("A requested report is missing verified chart figures. Review its figures or narrow the report selection.")

    # FY 2025–26 denotes one financial year ending in 2026.
    text = re.sub(r"(20\d{2})\s*[-–/]\s*(\d{2})\b", lambda m: "20"+m[2], text)
    text = re.sub(r"\bfy\s*['’]?(\d{2})\b", r"20\1", text)
    years = sorted({int(y) for y in re.findall(r"20\d{2}", text)})
    text = re.sub(r"20\d{2}", " ", text)
    allowed = set("""a an the me my us please can could would you i like want need make create draw
        show display give generate provide compare comparing comparison visualize visualise visualization
        visualisation plot plots plotting graph graphs chart charts pie donut doughnut bar bars bargraph
        bargraphs line scatter of for in across between and vs versus with by as from to over against
        each all three selected these companies company firms reports their consolidated revenue revenues
        operations share shares split distribution breakdown total growth rate percentage percent yoy
        year years on annual fiscal financial fy trend trends both last latest current previous prior
        two crore rupees rs inr""".split())
    if set(re.findall(r"[\w]+", text)) - allowed:
        raise ValueError("I can chart verified consolidated revenue and its year-on-year growth. Please specify a selected company, fiscal year or chart type.")
    if growth and kind in ("pie","donut"):
        raise ValueError("Growth rates have different denominators. Ask for a growth bar chart or a revenue-share pie chart.")
    if not years and re.search(r"\b(previous|prior)\b", text):
        years = sorted(set(rows.year - 1))
    if not years and (kind in ("pie","donut") or re.search(r"\b(latest|current)\b", text)):
        years = [max(rows.year)]
    values = []
    for row in rows.to_dict("records"):
        current = row["year"]
        series = {current: row["Growth (%)"]} if growth else {
            current-1:row["previous_crore"], current:row["revenue_crore"]}
        if any(y not in series for y in years):
            raise ValueError("The selected reports have insufficient verified figures for that fiscal year.")
        for year in years or sorted(series):
            values.append(dict(Company=row["Company"], FY=str(year), Value=series[year], Page=row["page"]))
    frame = pd.DataFrame(values)
    title = "Year-on-year revenue growth" if growth else "Consolidated revenue from operations"
    labels = {"Value":"Growth (%)" if growth else "₹ crore","FY":"Fiscal year ending March","Page":"Source PDF page"}
    if kind in ("pie","donut"):
        if frame.FY.nunique() != 1 or frame.Value.sum() <= 0:
            raise ValueError("A revenue-share chart needs one fiscal year with positive combined revenue.")
        fig = px.pie(frame, names="Company", values="Value", hole=0.45 if kind=="donut" else 0,
                     title=f"Share of selected companies’ revenue · FY {frame.FY.iloc[0]}", hover_data=["Page"], labels=labels)
    elif kind == "bar":
        fig = px.bar(frame, x="Company", y="Value", color="FY", barmode="group",
                     title=title, labels=labels, hover_data=["Page"])
    else:
        func = px.line if kind=="line" else px.scatter
        fig = func(frame, x="FY", y="Value", color="Company", title=title, labels=labels, hover_data=["Page"])
        if kind=="line":
            fig.update_traces(mode="lines+markers")
        fig.update_xaxes(type="category")
    fig.update_layout(height=320, margin=dict(l=10,r=10,t=45,b=10))
    return fig, rows
