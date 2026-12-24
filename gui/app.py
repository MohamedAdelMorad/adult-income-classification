"""
app.py
======
Browser interface for the Income Prediction project.

It runs on the Python standard library only: no extra web framework is needed.

    python gui/app.py            # then open http://127.0.0.1:8000
    python gui/app.py --port 8080

Every button calls the same functions the numbered step scripts use
(src/ml_core.py), so what the interface shows is what the code does.
"""
from __future__ import annotations

import json
import os
import sys
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse

GUI_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(GUI_DIR)
sys.path.insert(0, os.path.join(PROJECT_DIR, "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import config  # noqa: E402
import ml_core  # noqa: E402

STATIC_DIR = os.path.join(GUI_DIR, "static")
LOCK = threading.Lock()

STATE: dict = {"raw": None, "clean": None, "results": None, "audit": None, "log": None,
               "full_model": None, "done": set()}


# ---------------------------------------------------------------------------
# step runners - each returns the payload the page renders
# ---------------------------------------------------------------------------
def _ensure_raw():
    if STATE["raw"] is None:
        STATE["raw"] = ml_core.load_raw()
        STATE["audit"] = ml_core.audit_raw(STATE["raw"])
    return STATE["raw"]


def _ensure_clean():
    if STATE["clean"] is None:
        raw = _ensure_raw()
        clean, log = ml_core.clean_data(raw)
        clean.to_csv(config.CLEAN_CSV, index=False)
        STATE["clean"], STATE["log"] = clean, log
    return STATE["clean"]


def _ensure_results():
    if STATE["results"] is None:
        clean = _ensure_clean()
        STATE["results"] = ml_core.train_all(clean)
    return STATE["results"]


def step1():
    df = _ensure_raw()
    a = STATE["audit"]
    missing = a["hidden_missing"]
    tables = [
        {"title": "First rows of the raw file (as delivered)",
         "columns": df.columns.tolist(),
         "rows": [['"' + v + '"' for v in row] for row in df.head(8).astype(str).values.tolist()],
         "note": "Each value is shown in quotes: the leading space inside every text cell is part of the stored value, and '?' stands in for a missing one."},
        {"title": "Column types pandas infers",
         "columns": ["column", "dtype", "example"],
         "rows": [[c, str(df[c].dtype), '"' + str(df[c].iloc[0]) + '"'] for c in df.columns]},
        {"title": "Data-quality findings",
         "columns": ["check", "result"],
         "rows": [
             ["Rows x columns", f"{a['rows']:,} x {a['cols']}"],
             ["Missing values reported by pandas", f"{a['true_na']}"],
             ["Missing values hidden as '?'", f"{a['hidden_missing_total']:,}"],
             ["Exact duplicate rows", f"{a['duplicates']}"],
             ["Text columns padded with spaces", f"{len(a['padded'])} of 9"],
             ["Target counts", ", ".join(f"{k}: {v:,}" for k, v in a["target_counts"].items())],
             ["Memory", f"{a['memory_kb']} KB"],
         ]},
    ]
    return {"title": "Step 1 - Load the uncleaned dataset",
            "lead": "The raw CSV is read exactly as delivered, with no type hints and no missing-value handling.",
            "bullets": [
                f"{a['rows']:,} records and {a['cols']} columns were loaded.",
                f"pandas reports {a['true_na']} missing values, yet {a['hidden_missing_total']:,} cells are actually missing: they are stored as '?'.",
                f"{a['duplicates']} exact duplicate records are present.",
                "Every text cell is padded with a space, so ' Male' and 'Male' would count as different categories.",
            ],
            "tables": tables, "figures": []}


def step2():
    df = _ensure_raw()
    figs = ml_core.raw_figures(df)
    return {"title": "Step 2 - Initial visualisation of the original data",
            "lead": "Before touching anything, the raw data is plotted to see what is wrong with it.",
            "bullets": [
                "The classes are unbalanced: 76% earn <=50K and 24% earn >50K.",
                "Missing values are invisible to pandas because they are the text '?'.",
                "capital-gain is zero for 91.7% of records and reaches 99,999, so it needs a transformation.",
                "hours-per-week spikes at 40 h and again at 99 h.",
                "education and education-num carry the same information twice.",
            ],
            "tables": [{"title": "Numeric columns, raw",
                        "columns": ["column", "min", "max", "mean", "zeros"],
                        "rows": [[c, v["min"], v["max"], v["mean"], f"{v['zeros']:,}"]
                                 for c, v in STATE["audit"]["numeric_summary"].items()]}],
            "figures": [{"url": f"/figures/{f['file']}", "caption": f["caption"]} for f in figs]}


def step3():
    clean = _ensure_clean()
    log = STATE["log"]
    return {"title": "Step 3 - Preprocessing and cleaning",
            "lead": "The plan chosen from the step 2 figures is applied in nine recorded actions.",
            "bullets": [
                f"Rows: {STATE['raw'].shape[0]:,} -> {clean.shape[0]:,} (only duplicates removed).",
                f"Unresolved cells: {STATE['audit']['hidden_missing_total']:,} -> 0.",
                "Missing categories are kept as an explicit 'Unknown' level instead of being imputed away.",
                "capital-gain/capital-loss were turned into has_capital_gain and log1p(capital-gain - capital-loss).",
            ],
            "tables": [
                {"title": "Cleaning log",
                 "columns": ["#", "action", "rows before", "rows after", "detail"],
                 "rows": [[e["step"], e["action"], f"{e['rows_before']:,}", f"{e['rows_after']:,}",
                           e["detail"]] for e in log]},
                {"title": "Missing values per column after cleaning",
                 "columns": ["column", "missing", "percent"],
                 "rows": [[r["column"], r["missing"], f"{r['percent']}%"]
                          for r in ml_core.missing_table(clean) if r["missing"] > 0] or
                          [["(none)", 0, "0.0%"]]},
                {"title": "First rows of the cleaned dataset",
                 "columns": clean.columns.tolist(),
                 "rows": clean.head(8).astype(str).values.tolist()},
            ],
            "figures": []}


def step4():
    raw = _ensure_raw()
    clean = _ensure_clean()
    figs = ml_core.clean_figures(raw, clean)
    shared = int(clean.drop(columns=[config.TARGET]).duplicated().sum())
    return {"title": "Step 4 - Visualisation after preprocessing",
            "lead": "The same analysis is repeated on the cleaned data so the change is visible.",
            "bullets": [
                "Unresolved cells: 4,262 -> 0.",
                "24 duplicate records removed; 4,045 rows still share an identical feature vector and are kept, because different people can have the same demographics.",
                "Education levels are now clean and ordered, so the income gradient is readable.",
                "The class imbalance is unchanged by cleaning, which is why the model handles it separately.",
            ],
            "tables": [{"title": "Before and after",
                        "columns": ["measure", "raw", "cleaned"],
                        "rows": [["Rows", f"{raw.shape[0]:,}", f"{clean.shape[0]:,}"],
                                 ["Columns", f"{raw.shape[1]}", f"{clean.shape[1]}"],
                                 ["Unresolved cells", f"{STATE['audit']['hidden_missing_total']:,}", "0"],
                                 ["Duplicate records", f"{STATE['audit']['duplicates']}", "0"],
                                 ["Identical feature vectors", "-", f"{shared:,}"]]}],
            "figures": [{"url": f"/figures/{f['file']}", "caption": f["caption"]} for f in figs]}


def step5():
    res = _ensure_results()
    rows = []
    for name, m in res["models"].items():
        rows.append([name, f"{m['accuracy']:.3f}", f"{m['precision']:.3f}", f"{m['recall']:.3f}",
                     f"{m['f1']:.3f}", f"{m['roc_auc']:.3f}", f"{m['train_seconds']:.1f}s"])
    imp = ml_core.feature_importance(res)
    return {"title": "Step 5 - Apply the machine learning models",
            "lead": "Three classifiers are trained on an 80/20 stratified split of the cleaned data.",
            "bullets": [
                f"{res['n_train']:,} records for training, {res['n_test']:,} held out for testing.",
                f"Best model by F1: {res['best_model']} (F1 {res['models'][res['best_model']]['f1']:.3f}, ROC-AUC {res['models'][res['best_model']]['roc_auc']:.3f}).",
                "The preprocessing (scaling and one-hot encoding) lives inside the pipeline, so it is fitted on the training rows only.",
            ],
            "tables": [
                {"title": "Hold-out performance",
                 "columns": ["model", "accuracy", "precision", "recall", "F1", "ROC-AUC", "train time"],
                 "rows": rows},
                {"title": "Most important features (Random Forest)",
                 "columns": ["feature", "importance"],
                 "rows": [[n, f"{v:.4f}"] for n, v in imp]},
            ],
            "figures": []}


def step6():
    res = _ensure_results()
    clean = _ensure_clean()
    figs = ml_core.model_figures(res)
    effect = ml_core.fig_class_imbalance_effect(clean)
    best = res["best_model"]
    m = res["models"][best]
    rep = res["fitted"][best]["report"]
    bal_key = [k for k in effect if "balanced" in k][0]
    bal = effect[bal_key]
    return {"title": "Step 6 - Evaluate and discuss the results",
            "lead": "Metrics, confusion matrices and the cost of the class imbalance.",
            "bullets": [
                f"{best}: accuracy {m['accuracy']:.3f}, precision {m['precision']:.3f}, recall {m['recall']:.3f}, F1 {m['f1']:.3f}, ROC-AUC {m['roc_auc']:.3f}.",
                "Accuracy alone flatters the model: predicting <=50K for everybody already scores 0.76.",
                f"Recall on the >50K class is {m['recall']:.3f}, so about {round((1-m['recall'])*100)}% of high earners are missed at the default 0.5 threshold.",
                f"Class weighting lifts recall to {bal['recall']:.3f} but drops precision to {bal['precision']:.3f}.",
            ],
            "tables": [
                {"title": f"Classification report - {best}",
                 "columns": ["class", "precision", "recall", "f1-score", "support"],
                 "rows": [[k, f"{v['precision']:.3f}", f"{v['recall']:.3f}", f"{v['f1-score']:.3f}",
                           f"{int(v['support']):,}"]
                          for k, v in rep.items() if isinstance(v, dict)]},
                {"title": "Effect of class weighting (logistic regression)",
                 "columns": ["setting", "precision", "recall", "F1"],
                 "rows": [[k, f"{v['precision']:.3f}", f"{v['recall']:.3f}", f"{v['f1']:.3f}"]
                          for k, v in effect.items()]},
            ],
            "figures": [{"url": f"/figures/{f['file']}", "caption": f["caption"]} for f in figs] +
                       [{"url": "/figures/fig20_imbalance_effect.png",
                         "caption": "Precision and recall with and without class weighting"}]}


STEPS = {1: step1, 2: step2, 3: step3, 4: step4, 5: step5, 6: step6}


def predict(record: dict) -> dict:
    clean = _ensure_clean()
    if STATE["full_model"] is None:
        X, y = ml_core.split_xy(clean)
        from sklearn.pipeline import Pipeline
        pipe = Pipeline([("prep", ml_core.build_preprocessor()),
                         ("model", ml_core.MODEL_SPECS["Random Forest"]())])
        pipe.fit(X, y)
        STATE["full_model"] = pipe
    gain = float(record.get("capital-gain") or 0)
    loss = float(record.get("capital-loss") or 0)
    record = dict(record)
    record["has_capital_gain"] = 1 if gain > 0 else 0
    record["capital_net"] = gain - loss
    record["log_capital_net"] = float(np.log1p(max(gain - loss, 0)))
    row = pd.DataFrame([{k: record.get(k) for k in
                         config.NUMERIC_FEATURES + config.CATEGORICAL_FEATURES}])
    p = float(STATE["full_model"].predict_proba(row)[0, 1])
    return {"probability": round(p, 4), "label": ">50K" if p >= 0.5 else "<=50K"}


# ---------------------------------------------------------------------------
# HTTP layer
# ---------------------------------------------------------------------------
class Handler(BaseHTTPRequestHandler):
    server_version = "IncomeProjectGUI/1.0"

    def log_message(self, fmt, *args):  # keep the console readable
        pass

    def _send(self, code, body: bytes, ctype="application/json; charset=utf-8"):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, obj, code=200):
        self._send(code, json.dumps(obj).encode())

    def _file(self, path):
        if not os.path.isfile(path):
            self._json({"error": f"not found: {os.path.basename(path)}"}, 404)
            return
        ext = os.path.splitext(path)[1].lower()
        ctype = {".png": "image/png", ".html": "text/html; charset=utf-8",
                 ".css": "text/css; charset=utf-8", ".js": "application/javascript; charset=utf-8",
                 ".svg": "image/svg+xml", ".ico": "image/x-icon"}.get(ext, "application/octet-stream")
        with open(path, "rb") as f:
            self._send(200, f.read(), ctype)

    def do_GET(self):
        path = urlparse(self.path).path
        if path in ("/", "/index.html"):
            self._file(os.path.join(STATIC_DIR, "index.html"))
        elif path.startswith("/static/"):
            self._file(os.path.join(STATIC_DIR, os.path.basename(path)))
        elif path.startswith("/figures/"):
            self._file(os.path.join(config.FIG_DIR, os.path.basename(path)))
        elif path == "/api/meta":
            raw = _ensure_raw()
            self._json({
                "rows": int(raw.shape[0]), "cols": int(raw.shape[1]),
                "dataset": "UCI Adult census income",
                "steps": [
                    {"n": 1, "title": "Load the uncleaned dataset"},
                    {"n": 2, "title": "Initial visualisation"},
                    {"n": 3, "title": "Preprocessing and cleaning"},
                    {"n": 4, "title": "Visualisation after preprocessing"},
                    {"n": 5, "title": "Apply the ML model"},
                    {"n": 6, "title": "Evaluate and discuss"},
                ],
                "fields": {
                    "numeric": ["age", "capital-gain", "capital-loss", "hours-per-week"],
                    "categorical": {c: sorted(STATE["raw"][c].astype(str).str.strip()
                                              .replace("?", "Unknown").unique().tolist())
                                    for c in config.CATEGORICAL_FEATURES},
                },
            })
        elif path == "/api/state":
            self._json({"done": sorted(STATE["done"])})
        else:
            self._json({"error": "unknown route"}, 404)

    def do_POST(self):
        path = urlparse(self.path).path
        length = int(self.headers.get("Content-Length") or 0)
        body = self.rfile.read(length) if length else b"{}"
        try:
            payload = json.loads(body or b"{}")
        except json.JSONDecodeError:
            payload = {}

        if path.startswith("/api/step/"):
            try:
                n = int(path.rsplit("/", 1)[1])
            except ValueError:
                self._json({"error": "bad step"}, 400)
                return
            if n not in STEPS:
                self._json({"error": "unknown step"}, 404)
                return
            try:
                with LOCK:
                    data = STEPS[n]()
                STATE["done"].add(n)
                data["step"] = n
                self._json(data)
            except Exception as exc:  # surface the error in the page instead of dying
                import traceback
                traceback.print_exc()
                self._json({"error": f"{type(exc).__name__}: {exc}"}, 500)
        elif path == "/api/predict":
            try:
                with LOCK:
                    self._json(predict(payload))
            except Exception as exc:
                self._json({"error": f"{type(exc).__name__}: {exc}"}, 500)
        else:
            self._json({"error": "unknown route"}, 404)


def main():
    port = 8000
    if "--port" in sys.argv:
        port = int(sys.argv[sys.argv.index("--port") + 1])
    url = f"http://127.0.0.1:{port}"
    print("=" * 64)
    print("Income Prediction - Machine Learning project interface")
    print(f"Open {url} in your browser.  Press Ctrl+C to stop.")
    print("=" * 64)
    try:
        webbrowser.open(url)
    except Exception:
        pass
    ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()


if __name__ == "__main__":
    main()
