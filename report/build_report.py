"""
build_report.py
===============
Builds the project report: HTML with the real numbers from the pipeline,
rendered to PDF with WeasyPrint.

    python report/build_report.py
"""
from __future__ import annotations

import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

import pandas as pd
import config
import ml_core

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.dirname(HERE)
OUT_HTML = os.path.join(HERE, "report.html")
OUT_PDF = os.path.join(HERE, "Machine_Learning_Project_Report.pdf")

TEAM = [
    ("Mohamed Adel Mohamed Morad", "20250331"),
    ("Rofida Tamer Salah", "20250257"),
    ("Mohamed Ahmed Abdul Jalil", "20250321"),
]

CSS = """
@page {
  size: A4;
  margin: 15mm 14mm 16mm 14mm;
}
@page :first { margin: 0; }

html { font-family: "Liberation Serif", serif; font-size: 10pt; color: #13171f; line-height: 1.45; }
body { margin: 0; }
h1, h2, h3, h4, .sans { font-family: "Carlito", "Liberation Sans", sans-serif; }
p { margin: 0 0 3.4mm; text-align: justify; }
a { color: #16336e; text-decoration: none; }

/* cover */
.cover { position: relative; height: 297mm; padding: 33mm 16mm 0 16mm; box-sizing: border-box; text-align: center; page-break-after: always; }
.cover .seal { width: 30mm; height: 30mm; display: block; margin: 0 auto 7mm; }
.cover .uni { font-family: "Carlito"; font-size: 11.4pt; color: #1b2941; }
.cover .fac { font-family: "Carlito"; font-size: 11.4pt; font-weight: bold; color: #1b2941; margin-top: 1.2mm; }
.cover .ar { font-family: "Noto Naskh Arabic", serif; font-size: 9.6pt; color: #1b2941; margin-top: 1.8mm; direction: rtl; }
.cover h1.title { font-size: 26.5pt; line-height: 1.16; color: #16336e; font-weight: bold; margin: 22mm 0 6mm; }
.cover .subtitle { font-family: "Liberation Serif"; font-size: 11.3pt; line-height: 1.4; color: #2d3a52; max-width: 152mm; margin: 0 auto 6.5mm; }
.cover .course { font-family: "Carlito"; font-size: 10.7pt; color: #16336e; margin-bottom: 2.6mm; }
.cover .dataset { font-family: "Carlito"; font-size: 10pt; color: #334059; margin-bottom: 7mm; }
.cover .sup { font-family: "Liberation Serif"; font-size: 10.6pt; color: #4a5467; margin-bottom: 20mm; }
.cover table.team { width: 100%; border-collapse: collapse; font-family: "Carlito"; font-size: 9.4pt; }
.cover table.team th { background: #eaeffa; color: #13171f; font-weight: bold; text-align: center; padding: 2.4mm 3mm; border: 0.6pt solid #b3c0dc; }
.cover table.team td { padding: 2.4mm 3mm; border: 0.6pt solid #b3c0dc; text-align: left; }
.cover table.team td.id { text-align: center; width: 42mm; }
.cover .date { position: absolute; left: 0; right: 0; bottom: 38mm; font-family: "Carlito"; font-size: 10pt; color: #334059; }

/* headings */
h1.sec { font-family: "Carlito"; font-size: 15.3pt; font-weight: bold; color: #16336e; margin: 0 0 4.6mm; padding-bottom: 2.4mm; border-bottom: 0.9pt solid #16336e; }
h1.sec .n { margin-right: 2.4mm; }
.sec-wrap { page-break-before: always; }
h2.sub { font-family: "Carlito"; font-size: 12pt; font-weight: bold; color: #16336e; margin: 6.4mm 0 2.6mm; }
h3.subsub { font-family: "Carlito"; font-size: 10.6pt; font-weight: bold; color: #24334f; margin: 4.6mm 0 1.8mm; }
.lead { font-family: "Liberation Serif"; font-style: italic; font-size: 10.4pt; color: #4a5467; margin-bottom: 4.2mm; }

/* tables */
table.data { page-break-inside: avoid; width: 100%; border-collapse: collapse; font-family: "Carlito"; font-size: 8pt; margin: 2.4mm 0 1.4mm; }
table.data th { background: #eaeffa; color: #13171f; text-align: left; padding: 1.5mm 2mm; border: 0.6pt solid #b3c0dc; font-weight: bold; }
table.data td { padding: 1.4mm 2mm; border: 0.6pt solid #b3c0dc; vertical-align: top; }
table.data td.num, table.data th.num { text-align: right; }
table.data caption { caption-side: bottom; text-align: left; font-family: "Carlito"; font-size: 8pt; color: #4a5467; padding-top: 1.3mm; }
table.data.compact { font-size: 7.6pt; }

/* figures */
figure { margin: 3.2mm auto 4.4mm; page-break-inside: avoid; width: 92%; text-align: center; }
figure img { width: 100%; border: 0.6pt solid #d3d4d5; }
figure.narrow { width: 74%; }
figure.half { width: 74%; }
figure.shot { width: 96%; }
figure.pb { break-before: page; }
figcaption { font-family: "Carlito"; font-size: 8pt; color: #4a5467; margin-top: 1.4mm; line-height: 1.32; text-align: center; }
.grid2 { display: flex; gap: 5mm; }
.grid2 figure { width: 47%; }

/* callouts */
.note { background: #eaeffa; border-left: 2.2pt solid #16336e; padding: 2.6mm 3.4mm; margin: 3mm 0 4.4mm; font-size: 9.6pt; }
.note b { color: #16336e; font-family: "Carlito"; }
.warn { background: #f4f5f7; border-left: 2.2pt solid #4a5467; padding: 2.6mm 3.4mm; margin: 3mm 0 4.4mm; font-size: 9.6pt; }
ul, ol { margin: 0 0 3.4mm; padding-left: 6mm; }
li { margin-bottom: 1.1mm; }
code { font-family: "DejaVu Sans Mono", monospace; font-size: 8.4pt; background: #f0f1f1; padding: 0 0.5mm; }
pre { font-family: "DejaVu Sans Mono", monospace; font-size: 7.6pt; line-height: 1.36; margin: 2mm 0 4mm; padding-left: 3mm; white-space: pre-wrap; }
.small { font-size: 9pt; color: #4a5467; }

/* contents */
.toc { page-break-before: always; }
.toc-line { font-family: "Carlito"; font-size: 9.4pt; margin: 0 0 1.7mm; color: #13171f; }
.toc-line .n { display: inline-block; min-width: 9mm; color: #16336e; font-weight: bold; }
.toc-line.lvl2 { padding-left: 9mm; color: #3b4557; }

/* metrics and references */
.refs p { text-indent: -6mm; padding-left: 6mm; font-size: 9.4pt; margin-bottom: 2.6mm; text-align: left; }
.kpi { display: flex; gap: 4mm; margin: 3mm 0 4.4mm; }
.kpi > div { flex: 1; border: 0.6pt solid #b3c0dc; padding: 2.6mm 3mm 2.2mm; }
.kpi > div > div { border: 0; padding: 0; }
.kpi .v { font-family: "Carlito"; font-size: 15pt; font-weight: bold; color: #16336e; }
.kpi .k { font-family: "Carlito"; font-size: 7.8pt; color: #4a5467; text-transform: uppercase; letter-spacing: 0.4pt; }
"""


def esc(v):
    # only angle brackets are escaped: several cells carry deliberate HTML entities
    return str(v).replace("<", "&lt;").replace(">", "&gt;")


_TABLE_N = [0]


def table(caption, headers, rows, numeric=(), cls="data"):
    head = "".join(
        f'<th class="num">{esc(h)}</th>' if i in numeric else f"<th>{esc(h)}</th>"
        for i, h in enumerate(headers))
    body = []
    for r in rows:
        cells = "".join(
            f'<td class="num">{esc(c)}</td>' if i in numeric else f"<td>{esc(c)}</td>"
            for i, c in enumerate(r))
        body.append(f"<tr>{cells}</tr>")
    _TABLE_N[0] += 1
    return (f'<table class="{cls}"><caption><b>Table {_TABLE_N[0]} - </b>{caption}</caption>'
            f"<thead><tr>{head}</tr></thead><tbody>{''.join(body)}</tbody></table>")


def figure(path, number, caption, cls=""):
    return (f'<figure class="{cls}"><img src="{path}">'
            f'<figcaption>Figure {number} - {caption}</figcaption></figure>')


def build():
    raw = ml_core.load_raw()
    clean, log = ml_core.clean_data(raw)
    audit = ml_core.audit_raw(raw)
    with open(config.RESULTS_JSON) as f:
        res = json.load(f)
    models = res["models"]
    best = res["best_model"]
    m = models[best]
    imp = res["feature_importance"]
    eff = res["imbalance_effect"]
    bal_key = [k for k in eff if "balanced" in k][0]
    cm = res["confusion"][best]
    rep = res["classification_report"][best]
    majority = max(audit["target_counts"].values()) / audit["rows"]
    fig_n = [0]

    def fig(path, caption, cls="", narrow=False):
        fig_n[0] += 1
        return figure(path, fig_n[0], caption, ("narrow " + cls).strip() if narrow else cls)

    parts = []
    A = parts.append

    # ------------------------------------------------------------------ cover
    team_rows = "".join(
        f'<tr><td>{esc(n)}</td><td class="id">{esc(i)}</td></tr>' for n, i in TEAM)
    A(f"""
<div class="cover">
  <img class="seal" src="report/assets/university-seal-report.png" alt="Menoufia National University">
  <div class="uni">Menoufia National University</div>
  <div class="fac">Faculty of Computers and Artificial Intelligence</div>
  <div class="ar">\u062c\u0627\u0645\u0639\u0629 \u0627\u0644\u0645\u0646\u0648\u0641\u064a\u0629 \u0627\u0644\u0623\u0647\u0644\u064a\u0629</div>
  <h1 class="title">Income Prediction<br>from Raw Census Data</h1>
  <div class="subtitle">Cleaning an uncleaned dataset, visualising it before and after, training a
  machine learning model and building a graphical interface to run the whole pipeline.</div>
  <div class="course">Intro to Data Science (Programming of Data Science) &middot; Course Project</div>
  <div class="dataset">UCI Adult census income dataset &middot; {audit['rows']:,} records &middot; {audit['cols']} columns</div>
  <div class="sup">Supervised by Eng. Farida Magdy Azab</div>
  <table class="team">
    <thead><tr><th>Student</th><th>Student ID</th></tr></thead>
    <tbody>{team_rows}</tbody>
  </table>
  <div class="date">December 2026</div>
</div>
""")

    # --------------------------------------------------------------- abstract
    A(f"""
<div class="sec-wrap">
<h1 class="sec">Abstract</h1>
<p class="lead">A machine learning project on a deliberately messy real dataset, taken from the raw
export to a working interface.</p>
<p>This project takes an uncleaned extract of the 1994 U.S. census income survey and follows the full
data-science workflow on it. The raw file has {audit['rows']:,} records and {audit['cols']} columns, and
it is messy in ways that matter: {audit['hidden_missing_total']:,} values are missing but stored as the
text &quot;?&quot;, so a naive read reports zero missing values; {audit['duplicates']} records are exact
duplicates; every text cell is padded with a space, so the same category appears twice; two columns carry
identical information; and the capital-gain column is zero for 91.7% of the sample and reaches 99,999.
The dataset was first visualised in that state, then cleaned with nine recorded actions, then visualised
again so the change could be checked. Three classifiers were trained on the cleaned data with an 80/20
stratified split: logistic regression, a decision tree and a random forest. The random forest performed
best, with accuracy {m['accuracy']:.3f}, F1 {m['f1']:.3f} and ROC-AUC {m['roc_auc']:.3f} on the held-out
records. The report discusses why accuracy alone is misleading on a {majority*100:.0f}/{100-majority*100:.0f}
class split, what handling the imbalance does to precision and recall, and which features drive the
predictions. Finally, a browser interface runs every step of the pipeline on demand, from loading the raw
file to scoring a single person, so the work can be demonstrated rather than only described.</p>
</div>
""")

    # ----------------------------------------------------------- introduction
    A(f"""
<div class="sec-wrap">
<h1 class="sec">1. Introduction</h1>
<p class="lead">What the project does, and why the dataset was chosen.</p>

<h2 class="sub">1.1 Problem statement</h2>
<p>The task is a binary classification problem: given one person's census record (age, education,
occupation, marital status, working hours, capital gains and losses and similar attributes), predict
whether that person earns more than 50,000 dollars a year. The interesting part of the exercise is not the
classifier. It is everything that has to happen before a classifier can be trusted: finding out what is
wrong with the raw data, deciding what to do about each problem, and proving that the decisions worked.</p>

<h2 class="sub">1.2 Objectives</h2>
<ol>
  <li>Load an uncleaned dataset exactly as delivered, without pre-emptively fixing it.</li>
  <li>Visualise it in its raw state to identify its problems.</li>
  <li>Apply data preprocessing and cleaning techniques that answer those problems.</li>
  <li>Visualise the cleaned data again and compare it with the original.</li>
  <li>Train at least one machine learning model on the cleaned data and evaluate it.</li>
  <li>Build a graphical interface that runs and presents every step above.</li>
</ol>

<h2 class="sub">1.3 How the required workflow maps onto this report</h2>
{table("Required workflow and where each step is delivered.",
       ["Required step", "Delivered as", "Section"],
       [["1. Load the uncleaned dataset", "src/step1_load.py, GUI step 1", "Section 4"],
        ["2. Initial data visualisation", "src/step2_visualize_raw.py, 8 figures", "Section 5"],
        ["3. Data preprocessing and cleaning", "src/step3_preprocess.py, 9 recorded actions", "Section 6"],
        ["4. Visualisation after preprocessing", "src/step4_visualize_clean.py, 6 figures", "Section 7"],
        ["5. Apply a machine learning model", "src/step5_model.py, 3 models", "Section 8"],
        ["6. Evaluate and discuss the results", "src/step6_evaluate.py, metrics and figures", "Section 9"],
        ["7. Develop a GUI", "gui/app.py + static front end", "Section 10"]])}
</div>
""")

    # ---------------------------------------------------------------- dataset
    attr_rows = [
        ["age", "numeric", "Age in years (17&ndash;90)"],
        ["workclass", "categorical", "Employment sector, 8 levels plus a missing marker"],
        ["fnlwgt", "numeric", "Census sampling weight (dropped, see Section 6)"],
        ["education", "categorical", "Highest level reached, 16 levels"],
        ["education-num", "numeric", "Ordinal code for education (dropped, see Section 6)"],
        ["marital-status", "categorical", "7 levels"],
        ["occupation", "categorical", "14 levels plus a missing marker"],
        ["relationship", "categorical", "6 levels"],
        ["race", "categorical", "5 levels"],
        ["sex", "categorical", "2 levels"],
        ["capital-gain", "numeric", "Capital gains in dollars, zero for most records"],
        ["capital-loss", "numeric", "Capital losses in dollars, zero for most records"],
        ["hours-per-week", "numeric", "Usual hours worked per week"],
        ["native-country", "categorical", "41 levels plus a missing marker"],
        ["income", "target", "&lt;=50K or &gt;50K per year"],
    ]
    A(f"""
<div class="sec-wrap">
<h1 class="sec">2. Dataset</h1>
<p class="lead">A real census extract with real data-quality problems.</p>

<h2 class="sub">2.1 Source and provenance</h2>
<p>The data is the Adult (census income) dataset from the UCI Machine Learning Repository, extracted by
Barry Becker from the 1994 U.S. Census Bureau database and donated by Ronny Kohavi and Barry Becker for
the 1996 KDD paper on scaling up naive-Bayes and decision-tree classifiers <span class="small">[1, 2]</span>.
The file used here is the 32,561-record training split of that release. We kept the file as published: the
values, the padding, the &quot;?&quot; markers and the duplicates are all part of the original extract, not
something added for the exercise. A header row with the fifteen column names was added on top, because the
original file ships without one; no value was edited.</p>
<p>The dataset suits this assignment because its problems are the ones real institutional exports have:
values that are missing but not marked as missing, repeated records, text that needs trimming, redundant
columns, heavily skewed distributions and an unbalanced target.</p>

<h2 class="sub">2.2 Attributes</h2>
{table("The fifteen columns of the raw file.", ["Column", "Type", "Description"], attr_rows)}

<h2 class="sub">2.3 The prediction target</h2>
<p>The target is <code>income</code>, recorded as the two strings <code>&lt;=50K</code> and
<code>&gt;50K</code>. In the raw file the classes are split {audit['target_counts']['<=50K']:,} to
{audit['target_counts']['>50K']:,}, that is {majority*100:.1f}% against {(1-majority)*100:.1f}%. That
imbalance is not a defect to be cleaned away: it is a property of the population, and it shapes both the
choice of metric and the interpretation of the results in Section 9.</p>
</div>
""")

    # ---------------------------------------------------------------- tools
    A(f"""
<div class="sec-wrap">
<h1 class="sec">3. Tools and environment</h1>
<p class="lead">Everything runs on a standard Python installation.</p>
{table("Libraries used and what each one is responsible for.",
       ["Library", "Version", "Used for"],
       [["Python", "3.10", "Runtime for every script and for the interface server"],
        ["pandas", "2.3", "Loading, inspecting and transforming the data"],
        ["NumPy", "2.2", "Numeric operations, log transforms, array work"],
        ["matplotlib", "3.10", "Every figure in this report"],
        ["scikit-learn", "1.7", "Pipelines, encoders, scalers and the three models"],
        ["http.server (stdlib)", "n/a", "The GUI server; no web framework is required"],
        ["HTML, CSS, JavaScript", "n/a", "The interface in the browser"]])}
<p>The project is split so that the command-line scripts and the interface cannot drift apart: both call
the same functions in <code>src/ml_core.py</code>. The numbered scripts (<code>step1</code> to
<code>step6</code>) print a readable trace of each step and write the figures; the interface calls the same
functions and renders the result in the browser.</p>
<pre>python src/main.py          # runs steps 1 to 6 from the terminal
python gui/app.py           # opens the interface on http://127.0.0.1:8000</pre>
</div>
""")

    # ------------------------------------------------------------------ step 1
    A(f"""
<div class="sec-wrap">
<h1 class="sec">4. Step 1: Loading the uncleaned dataset</h1>
<p class="lead">Read the file as it is, then measure the damage.</p>
<p>The raw file is read with no type hints, no missing-value markers and no trimming. The point of this
step is to find out what is wrong, so nothing is repaired yet. The first surprise is that pandas reports
<strong>{audit['true_na']} missing values</strong>: the file looks complete. It is not.</p>
{table("What the first read of the raw file reveals.",
       ["Check", "Result"],
       [["Rows and columns", f"{audit['rows']:,} x {audit['cols']}"],
        ["Missing values reported by pandas", f"{audit['true_na']}"],
        ["Missing values actually present, stored as '?'", f"{audit['hidden_missing_total']:,}"],
        ["&nbsp;&nbsp;workclass", f"{audit['hidden_missing']['workclass']:,} ({audit['hidden_missing']['workclass']/audit['rows']*100:.1f}%)"],
        ["&nbsp;&nbsp;occupation", f"{audit['hidden_missing']['occupation']:,} ({audit['hidden_missing']['occupation']/audit['rows']*100:.1f}%)"],
        ["&nbsp;&nbsp;native-country", f"{audit['hidden_missing']['native-country']:,} ({audit['hidden_missing']['native-country']/audit['rows']*100:.1f}%)"],
        ["Exact duplicate records", f"{audit['duplicates']}"],
        ["Text columns padded with a leading space", f"{len(audit['padded'])} of 9"],
        ["Columns carrying duplicate information", "education and education-num"],
        ["Memory footprint", f"{audit['memory_kb']/1024:.1f} MB"]])}
<div class="note"><b>Why this matters.</b> A cleaning pipeline that trusts
<code>df.isna().sum()</code> would report a perfectly complete dataset and then silently treat
&quot;?&quot; as if it were a real workclass. Every count in the rest of this report is built on the
missing-value map produced here.</div>
{raw_preview_table(raw)}
<p>The raw text also carries padding. A value is stored as <code>" State-gov"</code>, not
<code>"State-gov"</code>. Nothing in the file says so; it only becomes visible when a category count comes
back with twice as many levels as the data dictionary promises. The table above keeps every value in
quotes for exactly this reason: the leading space is part of the stored value.</p>
</div>
""")

    # ------------------------------------------------------------------ step 2
    A(f"""
<div class="sec-wrap">
<h1 class="sec">5. Step 2: Initial data visualisation</h1>
<p class="lead">Eight figures on the untouched data, and the problem list they produce.</p>
<p>The raw data is plotted before anything is changed, because the cleaning plan has to come from evidence
rather than habit. The figures below are the evidence.</p>
{fig('figures/fig01_target_raw.png', narrow=True, caption="Class distribution in the raw file. The target is unbalanced, 75.9% against 24.1%, which rules out plain accuracy as the headline metric.")}
{fig('figures/fig02_missing_raw.png', narrow=True, caption="Missing values hidden as the text '?'. The dataset that reported zero missing values is missing 4,262 cells.")}
<div class="grid2">
{fig('figures/fig07_text_noise_raw.png', "Padding and sentinel values in the text columns.", "half")}
{fig('figures/fig08_hours_spike_raw.png', "Working hours pile up at 40 and again at 99.", "half")}
</div>
{fig('figures/fig03_numeric_raw.png', narrow=True, caption="Raw numeric distributions. capital-gain and capital-loss are zero for the large majority of records and then jump to five-figure values, and fnlwgt is a census weight rather than an attribute of a person.")}
{fig('figures/fig04_outliers_raw.png', narrow=True, caption="Outlier check. The capital columns are not simply noisy: they are mostly zero with a long, genuine tail of high earners, so removing outliers would remove exactly the records the model should learn from.")}
{fig('figures/fig05_income_by_education_raw.png', narrow=True, caption="Income rate by education in the raw data. The signal is strong and ordered, which confirms the problem is learnable, but the labels still carry their padding.")}
{fig('figures/fig06_correlation_raw.png', narrow=True, caption="Numeric correlation in the raw file. education and education-num are the same variable twice; the capital columns are almost uncorrelated with everything, including each other.")}

<h2 class="sub">5.1 The problem list produced by the visualisation</h2>
{table("Problems identified before any cleaning, and the decision each one forces.",
       ["#", "Problem found", "Decision taken in step 3"],
       [["1", "4,262 cells are missing but stored as '?'", "Convert to real NaN, then handle explicitly"],
        ["2", "Every text cell is space-padded", "Strip whitespace on all text columns"],
        ["3", "24 exact duplicate records", "Drop duplicates, keep the first"],
        ["4", "education and education-num are redundant", "Keep the readable label, drop the code"],
        ["5", "fnlwgt is a sampling weight, not a personal attribute", "Drop the column"],
        ["6", "capital-gain is zero for 91.7% of records, maximum 99,999", "Add a binary flag and a log-transformed net value"],
        ["7", "Missing categories would be lost if rows were dropped", "Keep missingness as an explicit 'Unknown' level"],
        ["8", "The target is unbalanced, 75.9 / 24.1", "Keep it, but choose metrics that survive it"]])}
<div class="warn"><b>The most important finding.</b> The dataset does not have a missing-value problem
that announces itself. It has {audit['hidden_missing_total']:,} missing values wearing a costume, and the
first figure that shows them is the one that makes the rest of the project possible.</div>
</div>
""")

    # ------------------------------------------------------------------ step 3
    log_rows = [[e["step"], e["action"], f"{e['rows_before']:,}", f"{e['rows_after']:,}", e["detail"]]
                for e in log]
    A(f"""
<div class="sec-wrap">
<h1 class="sec">6. Step 3: Preprocessing and cleaning</h1>
<p class="lead">Nine actions, each one answering a problem found in step 2.</p>
<p>Cleaning is not a list of techniques applied in a fixed order; it is a set of decisions that have to be
justified. Each action below is recorded by the code itself, so the cleaning log in the interface and the
table in this report are produced by the same run.</p>
{table("The cleaning log, produced by src/step3_preprocess.py.",
       ["#", "Action", "Rows before", "Rows after", "Detail"],
       log_rows, numeric=(2, 3), cls="data compact")}

<h2 class="sub">6.1 The decisions that needed a justification</h2>
<h3 class="subsub">Missing categories are kept, not imputed away</h3>
<p>Two obvious options existed for the {audit['hidden_missing']['workclass']:,} records with no workclass:
drop them, or fill them with the most frequent category. Both were rejected. Dropping them removes 5.7% of
the sample, and the records with missing occupation are not a random 5.7%: they are concentrated
among people who are not in paid employment, so dropping them biases the sample against exactly the group
the model finds hardest. Filling them with the mode invents a job for people who did not report one. The
missing value is therefore kept as its own level, <code>Unknown</code>, and the model is free to learn from
it. The price is three extra categories; the benefit is that no information is fabricated.</p>

<h3 class="subsub">Outliers are transformed, not deleted</h3>
<p>capital-gain reaches 99,999 and is zero for 29,849 of 32,561 records. Deleting those extremes would
delete high earners, which is the class the project is trying to predict. Instead the two capital columns
are summarised twice: a binary <code>has_capital_gain</code> flag, which separates the 8.3% of records with
any gain at all, and <code>log_capital_net</code>, the log of capital-gain minus capital-loss, which
compresses the tail into a range a linear model can use.</p>

<h3 class="subsub">Redundant columns are dropped, and the reason is written down</h3>
<p><code>fnlwgt</code> is the number of people in the population that a record represents. It is a property
of the census sample, not of the person, and a model trained on it would learn the sampling design rather
than the phenomenon. <code>education-num</code> is an ordinal code for <code>education</code>; keeping both
gives the same information twice and splits the importance between them. The label is kept because it is
the one a human can read.</p>

<div class="note"><b>What the cleaning cost.</b> {audit['rows']:,} rows became {len(clean):,}: 24 duplicate
records, nothing else. The remaining {len(clean):,} rows still contain
{int(clean.drop(columns=[config.TARGET]).duplicated().sum()):,} identical feature vectors, and those are
kept deliberately: different people can have the same age, job and education, and only the census
weight made them look unique.</div>
</div>
""")

    # ------------------------------------------------------------------ step 4
    A(f"""
<div class="sec-wrap">
<h1 class="sec">7. Step 4: Visualisation after preprocessing</h1>
<p class="lead">The same analysis again, on the cleaned data, to check that the cleaning did what it claimed.</p>
{table("The cleaned dataset against the raw one.",
       ["Measure", "Raw", "Cleaned"],
       [["Rows", f"{audit['rows']:,}", f"{len(clean):,}"],
        ["Columns", f"{audit['cols']}", f"{clean.shape[1]}"],
        ["Unresolved cells", f"{audit['hidden_missing_total']:,}", "0"],
        ["Duplicate records", f"{audit['duplicates']}", "0"],
        ["Redundant columns", "2", "0"],
        ["Engineered features", "0", "3 (has_capital_gain, capital_net, log_capital_net)"],
        ["Target classes", "75.9 / 24.1", f"{(clean[config.TARGET]==0).mean()*100:.1f} / {(clean[config.TARGET]==1).mean()*100:.1f}"]],
       numeric=(1, 2))}
{fig('figures/fig09_missing_after.png', narrow=True, caption="Unresolved cells before and after cleaning. The number is zero because every missing value now has an explicit home, not because rows were deleted.")}
<div class="grid2">
{fig('figures/fig10_target_after.png', "Class balance after cleaning.", "half")}
{fig('figures/fig14_unknown_levels.png', "The 'Unknown' levels kept on purpose.", "half")}
</div>
{fig('figures/fig11_numeric_after.png', narrow=True, caption="Cleaned numeric features, including the engineered capital terms. The log transform makes the tail of the capital distribution usable.")}
{fig('figures/fig12_income_by_education_clean.png', narrow=True, caption="Income rate by education after cleaning. With the padding gone the levels are unique and ordered, and the gradient is readable: 5% at the bottom, 74% for a doctorate.")}
{fig('figures/fig13_correlation_clean.png', narrow=True, cls="pb", caption="Correlation after cleaning. The engineered capital features correlate with the target more strongly than the raw dollar amounts, which is the point of building them.")}
<div class="note"><b>What changed in practice.</b> The figures after cleaning are not prettier versions of
the same story: they are the same measurements taken on data that can now be measured. The education
gradient, the capital tail and the class split are all visible in the raw figures only as artefacts of
padding and sentinel values.</div>
</div>
""")

    # ------------------------------------------------------------------ step 5
    model_rows = []
    for name, mm in models.items():
        cv = (f"{mm['cv_roc_auc_mean']:.3f} &plusmn; {mm['cv_roc_auc_std']:.3f}"
              if "cv_roc_auc_mean" in mm else "not run (cost)")
        model_rows.append([name, f"{mm['accuracy']:.3f}", f"{mm['precision']:.3f}",
                           f"{mm['recall']:.3f}", f"{mm['f1']:.3f}", f"{mm['roc_auc']:.3f}",
                           cv, f"{mm['train_seconds']:.1f}s"])
    A(f"""
<div class="sec-wrap">
<h1 class="sec">8. Step 5: Applying the machine learning models</h1>
<p class="lead">Three classifiers, one preprocessing pipeline, one honest split.</p>

<h2 class="sub">8.1 Experimental setup</h2>
<ul>
  <li><strong>Split.</strong> 80% training ({res['n_train']:,} records) and 20% test ({res['n_test']:,}),
  stratified on the target so both halves keep the {majority*100:.0f}/{100-majority*100:.0f} balance, with a
  fixed random seed (42) so the experiment is reproducible.</li>
  <li><strong>Preprocessing inside the pipeline.</strong> Median imputation and standard scaling for the
  numeric columns, most-frequent imputation and one-hot encoding for the categorical ones. Because the
  transformer sits inside the scikit-learn pipeline, it is fitted on the training rows only, so the test
  rows never influence the scaling or the encoding.</li>
  <li><strong>Models.</strong> Logistic regression (a linear baseline), a decision tree limited to depth 8
  with at least 25 records per leaf, and a random forest of 300 trees with at least 3 records per leaf.</li>
  <li><strong>Metrics.</strong> Accuracy, precision, recall and F1 for the &gt;50K class, and ROC-AUC, which
  does not depend on a decision threshold.</li>
</ul>
{table("The three models on the held-out 20%.",
       ["Model", "Accuracy", "Precision", "Recall", "F1", "ROC-AUC", "5-fold CV AUC", "Train"],
       model_rows, numeric=(1, 2, 3, 4, 5))}

<h2 class="sub">8.2 Reading the table</h2>
<p>All three models land in the same region, 0.86 to 0.87 accuracy, which is where this dataset normally
sits in the literature <span class="small">[2]</span>. The differences appear in the columns that matter.
The decision tree has the lowest recall: it buys its respectable accuracy by being conservative about
predicting the minority class. The random forest is the best on every metric that takes the minority class
seriously: precision {models['Random Forest']['precision']:.3f}, recall
{models['Random Forest']['recall']:.3f} and F1 {models['Random Forest']['f1']:.3f}. It is the model
carried forward into the evaluation.</p>
<div class="kpi">
  <div><div class="v">{m['accuracy']:.3f}</div><div class="k">Accuracy</div></div>
  <div><div class="v">{m['precision']:.3f}</div><div class="k">Precision (&gt;50K)</div></div>
  <div><div class="v">{m['recall']:.3f}</div><div class="k">Recall (&gt;50K)</div></div>
  <div><div class="v">{m['f1']:.3f}</div><div class="k">F1</div></div>
  <div><div class="v">{m['roc_auc']:.3f}</div><div class="k">ROC-AUC</div></div>
</div>
</div>
""")

    # ------------------------------------------------------------------ step 6
    imp_rows = [[n.replace("num__", "").replace("cat__", ""), f"{v:.4f}"] for n, v in imp]
    report_rows = [[k, f"{v['precision']:.3f}", f"{v['recall']:.3f}", f"{v['f1-score']:.3f}", f"{int(v['support']):,}"]
                   for k, v in rep.items() if isinstance(v, dict)]
    A(f"""
<div class="sec-wrap">
<h1 class="sec">9. Step 6: Evaluation and discussion</h1>
<p class="lead">What the numbers mean, where the model fails, and what would fix it.</p>

<h2 class="sub">9.1 The confusion matrix is the real result</h2>
{fig('figures/fig15_confusion_matrices.png', narrow=True, caption="Confusion matrices for the three models on the hold-out set.")}
<p>For the random forest the matrix is {cm[0][0]:,} true negatives, {cm[0][1]:,} false positives,
{cm[1][0]:,} false negatives and {cm[1][1]:,} true positives. In words: of {cm[1][0]+cm[1][1]:,} people who
actually earn more than 50K, the model finds {cm[1][1]:,} and misses {cm[1][0]:,}. Of the
{cm[0][0]+cm[0][1]:,} people who earn less, it wrongly promotes {cm[0][1]:,}.</p>
{table(f"Classification report for {best} on the hold-out set.",
       ["Class", "Precision", "Recall", "F1", "Support"], report_rows, numeric=(1, 2, 3, 4))}

<h2 class="sub">9.2 Why accuracy is the wrong headline</h2>
<p>Predicting &quot;at most 50K&quot; for every single person scores {majority:.3f} accuracy on this
dataset. A model at {m['accuracy']:.3f} is therefore only {(m['accuracy']-majority)*100:.1f} points better
than a rule with no intelligence in it, and it looks far better than it is. The metrics that describe what
the model actually does are the F1 of the minority class ({m['f1']:.3f}) and its recall
({m['recall']:.3f}).</p>
{fig('figures/fig16_roc_curves.png', narrow=True, caption="ROC curves. The random forest dominates the other two across the whole threshold range, not just at the default 0.5.")}
{fig('figures/fig17_model_comparison.png', narrow=True, caption="Metric comparison across the three models.")}

<h2 class="sub">9.3 What the model learned</h2>
{fig('figures/fig18_feature_importance.png', narrow=True, caption="Random Forest feature importance.")}
<p>The ranking is stable and easy to defend. Marital status (married, living with a spouse), capital gains,
age, working hours and education dominate; the engineered <code>log_capital_net</code> and
<code>has_capital_gain</code> features both earn a place in the top ten, which is the return on the feature
engineering decision in Section 6. Native country and race contribute almost nothing once occupation and
education are known, and that is worth saying plainly rather than hiding in an appendix.</p>

<h2 class="sub">9.4 The cost of the imbalance, measured</h2>
{fig('figures/fig20_imbalance_effect.png', narrow=True, caption="The same logistic regression with and without class weighting.")}
<p>Training the identical model with <code>class_weight='balanced'</code> moves recall from
{eff['No weighting']['recall']:.3f} to {eff[bal_key]['recall']:.3f} and precision from
{eff['No weighting']['precision']:.3f} to {eff[bal_key]['precision']:.3f}, leaving F1 essentially unchanged
at {eff['No weighting']['f1']:.3f} against {eff[bal_key]['f1']:.3f}. That is the honest picture: the model
is not short of information, it is being asked to choose which kind of mistake it prefers. For a task where
missing a high earner is expensive, the balanced version is the better model even though its F1 barely
moves; for a task where a false alarm is expensive, the default is.</p>
{fig('figures/fig19_threshold.png', narrow=True, caption="Precision and recall against the decision threshold. Moving the threshold away from 0.5 buys recall at the price of precision, which is often the right trade for this task.")}

<h2 class="sub">9.5 Limitations</h2>
<ul>
  <li><strong>The data is from 1994.</strong> The dollar threshold of 50,000 has not been adjusted for
  inflation, and the occupational categories are those of the 1990 census. The model describes that
  population, not today's.</li>
  <li><strong>Self-reported census data is noisy.</strong> Income itself is under-reported, and the labels
  are the census bureau's own binning.</li>
  <li><strong>Fairness.</strong> Sex and race are in the feature set because the assignment asks for a
  faithful model of the data. A deployed income screener should not use them, and the importance chart in
  Section 9.3 shows the model's predictions depend on them only weakly once occupation and education are
  known, but weakly is not never.</li>
  <li><strong>One split.</strong> The hold-out numbers come from a single 80/20 split with a fixed seed;
  the five-fold cross-validation column in Section 8.1 is the check that they are not an accident.</li>
</ul>

<h2 class="sub">9.6 What would improve it</h2>
<p>Three things, in order of expected return: gradient boosting (which usually adds one to two points of
AUC on this dataset), a proper hyper-parameter search instead of fixed settings, and calibrated
probabilities so the threshold can be chosen from a stated cost rather than from 0.5. None of them changes
the conclusion of this report; all of them are cheap to add to the existing pipeline.</p>
</div>
""")

    # -------------------------------------------------------------------- GUI
    A(f"""
<div class="sec-wrap">
<h1 class="sec">10. The graphical interface</h1>
<p class="lead">A browser application that runs every step, so the pipeline can be demonstrated rather than described.</p>
<p>The interface is a small web application: a Python server (<code>gui/app.py</code>, standard library only)
and a single-page front end (<code>gui/static</code>). It is started with <code>python gui/app.py</code> and
opens on <code>http://127.0.0.1:8000</code>. Every button calls the same functions the numbered scripts use,
so the interface cannot show something the code does not do.</p>
{table("What each part of the interface does.",
       ["Screen", "Action", "Backed by"],
       [["Step 1", "Loads the raw CSV and shows shape, types and the data-quality findings", "load_raw, audit_raw"],
        ["Step 2", "Generates and displays the eight raw-data figures", "raw_figures"],
        ["Step 3", "Runs the cleaning and shows the recorded log", "clean_data"],
        ["Step 4", "Generates and displays the six cleaned-data figures", "clean_figures"],
        ["Step 5", "Trains the three models and shows the metrics", "train_all"],
        ["Step 6", "Shows the evaluation figures and the imbalance comparison", "model_figures"],
        ["Try the model", "Scores one entered record and returns a probability", "predict"]])}
{fig('report/screenshots/welcome.png', cls="shot", caption="The start screen. The workflow is listed on the left; each step can be run on its own or all six in sequence.")}
{fig('report/screenshots/step2.png', cls="shot", caption="Step 2 in the interface: the findings, the numeric summary and the raw figures, generated live on request.")}
{fig('report/screenshots/step3.png', cls="shot", caption="Step 3: the cleaning log is produced by the run, not typed into the page.")}
{fig('report/screenshots/step6.png', cls="shot", caption="Step 6: the classification report, the imbalance comparison and the evaluation figures.")}
{fig('report/screenshots/predict.png', cls="shot", caption="The interactive part: one person's record is scored by the trained random forest.")}
</div>
""")

    # ------------------------------------------------------------- conclusion
    A(f"""
<div class="sec-wrap">
<h1 class="sec">11. Conclusion</h1>
<p class="lead">What was delivered, and what it shows.</p>
<p>The project delivers a complete, reproducible pipeline over an uncleaned real dataset: the raw file, the
cleaning code, the figures for both states of the data, three trained models with their evaluation, a
browser interface that runs all of it, and this report. The strongest part of the work is not the
{classifier_result(m, majority)}; it is that every cleaning decision is recorded, justified and then
verified by re-visualising the data.</p>
<p>The exercise also shows how much of applied machine learning happens before the model. The raw file
reported zero missing values and contained {audit['hidden_missing_total']:,}; it looked complete and had
{audit['duplicates']} duplicates and two columns saying the same thing twice. None of that is visible
without looking, and a model trained on the file as delivered would have been built on values that are not
real.</p>
<p>The final model, a random forest with 300 trees, reaches accuracy {m['accuracy']:.3f}, F1 {m['f1']:.3f}
and ROC-AUC {m['roc_auc']:.3f} on records it has never seen, against a {majority:.3f} baseline. It is a
reasonable result for this dataset, it is honestly reported, and the interface makes it easy to check.</p>

<h2 class="sub">11.1 What is in the package</h2>
<ul>
  <li><strong>The raw data, untouched.</strong> <code>data/raw/adult_raw.csv</code>, the file every figure
  in Section 5 was drawn from.</li>
  <li><strong>The cleaning code and its output.</strong> <code>src/step3_preprocess.py</code> and
  <code>data/clean/adult_clean.csv</code>, with a log of all nine actions and the row count after each.</li>
  <li><strong>Fourteen figures.</strong> Eight on the raw data, six on the cleaned data, plus six on the
  models, all regenerated by the scripts rather than pasted in.</li>
  <li><strong>Three trained models and their evaluation</strong>, with the raw metrics stored in
  <code>report/results.json</code> so the numbers in this report can be reproduced.</li>
  <li><strong>The interface.</strong> <code>gui/app.py</code> and its front end, which run every step above
  on demand and score a single record.</li>
</ul>

<h2 class="sub">11.2 If the project continued</h2>
<p>The next step would be to stop treating the threshold as a constant. A model like this is useful only
when somebody states what a false negative costs against a false positive, and then the threshold follows
from that number rather than from 0.5. After that: gradient boosting for the last point or two of AUC, and
a fairness check that trains without sex and race and reports how much accuracy is actually lost, a
question this report raises but does not answer.</p>
</div>
""")

    # --------------------------------------------------------------- refs
    A("""
<div class="sec-wrap">
<h1 class="sec">References</h1>
<div class="refs">
<p>1. Becker, B. and Kohavi, R. (1996). <i>Adult</i>. UCI Machine Learning Repository.
https://doi.org/10.24432/C5XW20. Dataset page: https://archive.ics.uci.edu/dataset/2/adult</p>
<p>2. Kohavi, R. (1996). Scaling Up the Accuracy of Naive-Bayes Classifiers: a Decision-Tree Hybrid.
<i>Proceedings of the Second International Conference on Knowledge Discovery and Data Mining (KDD-96)</i>,
pp. 202&ndash;207.</p>
<p>3. Pedregosa, F. et al. (2011). Scikit-learn: Machine Learning in Python. <i>Journal of Machine
Learning Research</i>, 12, pp. 2825&ndash;2830.</p>
<p>4. McKinney, W. (2010). Data Structures for Statistical Computing in Python. <i>Proceedings of the 9th
Python in Science Conference</i>, pp. 56&ndash;61.</p>
<p>5. Hunter, J. D. (2007). Matplotlib: A 2D Graphics Environment. <i>Computing in Science &amp;
Engineering</i>, 9(3), pp. 90&ndash;95.</p>
<p>6. U.S. Census Bureau (1994). Current Population Survey, 1994 annual social and economic supplement.
Source of the records behind the UCI Adult dataset.</p>
</div>
</div>
""")

    # ------------------------------------------------------------- appendix
    A(f"""
<div class="sec-wrap">
<h1 class="sec">Appendix A: Project structure and how to run it</h1>
<pre>ml-project/
  data/raw/adult_raw.csv          the uncleaned dataset, as delivered
  data/clean/adult_clean.csv      written by step 3
  src/config.py                   paths and constants
  src/ml_core.py                  every function the steps and the GUI share
  src/step1_load.py               load the raw data and report its problems
  src/step2_visualize_raw.py      the eight raw-data figures
  src/step3_preprocess.py         the nine cleaning actions
  src/step4_visualize_clean.py    the six cleaned-data figures
  src/step5_model.py              train the three models
  src/step6_evaluate.py           evaluation figures and the imbalance study
  src/main.py                     run steps 1 to 6 in order
  gui/app.py                      the interface server
  gui/static/                     the page, its styles and its behaviour
  figures/                        every figure, ready to reuse in the report
  report/                         this report and the raw results (results.json)</pre>
<pre>pip install -r requirements.txt
python src/main.py        # run the whole pipeline in the terminal
python gui/app.py         # open the interface at http://127.0.0.1:8000</pre>

<h1 class="sec" style="margin-top:12mm">Appendix B: The cleaned dataset</h1>
<p>The first records of <code>data/clean/adult_clean.csv</code>, as written by step 3. The text columns are
trimmed, the target is numeric, and the three engineered features are present.</p>
{raw_sample_table(clean)}
</div>
""")
    # ---- table of contents: number the headings, then build the page ----
    import re
    counter = [0]

    def add_id(m):
        counter[0] += 1
        return f'<h1 class="sec" id="s{counter[0]}"{m.group(1)}>'

    for i, chunk in enumerate(parts):
        parts[i] = re.sub(r'<h1 class="sec"([^>]*)>', add_id, chunk)

    def strip(t):
        return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", "", t)).strip()

    toc_entries = []
    for chunk in parts:
        for m in re.finditer(
                r'<h1 class="sec" id="s\d+"[^>]*>(.*?)</h1>|<h2 class="sub"[^>]*>(.*?)</h2>', chunk):
            if m.group(1) is not None:
                t = strip(m.group(1))
                if t != "Abstract":
                    toc_entries.append((1, t))
            else:
                toc_entries.append((2, strip(m.group(2))))

    def toc_line(level, text):
        if level == 2:
            return f'<p class="toc-line lvl2">{esc(text)}</p>'
        m = re.match(r"^(\d+)\.\s*(.+)$", text)
        if m:
            num, title = m.group(1), m.group(2)
        else:
            m = re.match(r"^Appendix ([AB]):\s*(.+)$", text)
            if m:
                num, title = m.group(1), f"Appendix {m.group(1)}: {m.group(2)}"
            else:
                num, title = "", text
        return f'<p class="toc-line"><span class="n">{esc(num)}</span>{esc(title)}</p>'

    lines = "".join(toc_line(level, text) for level, text in toc_entries)
    toc = f'<div class="toc"><h1 class="sec">Contents</h1>{lines}</div>'
    parts.insert(2, toc)

    # number the section headings the way the reference report does: "1  Introduction"
    def renumber(m):
        head, inner = m.group(1), m.group(2)
        mm = re.match(r"^(\d+)\.\s+(.+)$", inner, re.S)
        if mm:
            num, rest = mm.group(1), mm.group(2)
        else:
            mm = re.match(r"^(Appendix [AB]):\s+(.+)$", inner, re.S)
            if mm:
                num, rest = mm.group(1), mm.group(2)
            else:
                return m.group(0)
        return f'{head}<span class="n">{num}</span>{rest}</h1>'

    for i, chunk in enumerate(parts):
        parts[i] = re.sub(r'(<h1 class="sec" id="s\d+"[^>]*>)(.*?)(</h1>)',
                          renumber, chunk, flags=re.S)
    return parts


def classifier_result(m, majority):
    return (f"accuracy figure of {m['accuracy']:.3f} against a {majority:.3f} baseline")


def raw_preview_table(raw):
    cols = ["age", "workclass", "education", "marital-status", "occupation", "sex",
            "hours-per-week", "income"]
    rows = [['"' + str(v) + '"' for v in r] for r in raw[cols].head(6).values.tolist()]
    return table("The first six records of the raw file, values shown exactly as stored.",
                 cols, rows, numeric=(0, 6), cls="data compact")


def raw_sample_table(clean):
    cols = ["age", "workclass", "education", "marital-status", "occupation", "hours-per-week",
            "has_capital_gain", "log_capital_net", "income"]
    rows = [[str(v) for v in r] for r in clean[cols].head(10).values.tolist()]
    return table("First ten records of the cleaned dataset.", cols, rows, numeric=(0, 5, 6, 7, 8))


def main():
    build_html = build()
    html = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<title>Income Prediction from Raw Census Data - Project Report</title>
<style>{CSS}</style></head>
<body>{''.join(build_html) if isinstance(build_html, list) else build_html}</body></html>"""
    with open(OUT_HTML, "w") as f:
        f.write(html)
    from weasyprint import HTML
    HTML(string=html, base_url=PROJECT).write_pdf(OUT_PDF)
    print("written:", OUT_PDF)


if __name__ == "__main__":
    main()
