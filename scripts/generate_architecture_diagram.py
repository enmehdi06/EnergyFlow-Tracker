"""
Generates docs/assets/architecture.png -- a single-picture overview of
the whole pipeline, requested directly by an external reviewer (an
electrical engineering professor): "the first thing I want to see when
opening the README is a diagram."

Kept as a reproducible script (not a one-off image someone drew once) so
the diagram can be regenerated if the pipeline's structure changes --
an out-of-date architecture diagram is worse than no diagram, since it
actively misleads a reader about how the system works.

Requires the `graphviz` PYTHON package AND the Graphviz system binary
(the `dot` command) to be installed separately -- pip install graphviz
alone is not sufficient. See https://graphviz.org/download/.
"""

from pathlib import Path

import graphviz

OUTPUT_DIR = Path(__file__).resolve().parents[1] / "docs" / "assets"


def build_diagram() -> graphviz.Digraph:
    dot = graphviz.Digraph("architecture", format="png")
    dot.attr(rankdir="TB", bgcolor="white", fontname="Helvetica", nodesep="0.4", ranksep="0.55")
    dot.attr("node", fontname="Helvetica", fontsize="12", style="filled", shape="box", margin="0.25,0.15")
    dot.attr("edge", fontname="Helvetica", fontsize="10", color="#555555")

    with dot.subgraph(name="cluster_sources") as c:
        c.attr(label="Data Sources", style="dashed", color="#999999", fontsize="11")
        c.node("uci", "UCI Household\nPower Consumption\n(2006\u20132010, hourly)", fillcolor="#E3F2FD", color="#1565C0")
        c.node("weather", "Open-Meteo\nWeather API\n(temp, humidity,\nwind, sunrise/sunset)", fillcolor="#E3F2FD", color="#1565C0")

    dot.node("preprocess", "Preprocessing\n(missing values,\nhourly resample)", fillcolor="#FFF3E0", color="#E65100")
    dot.node("merge", "Merge\n(power + weather)", fillcolor="#FFF3E0", color="#E65100")
    dot.node("features", "Feature Engineering\n(lag, rolling, calendar,\nHDD/CDD, holiday, cyclical)", fillcolor="#FFF3E0", color="#E65100")

    with dot.subgraph(name="cluster_models") as c:
        c.attr(label="Modeling (tuned via Optuna, walk-forward validated)", style="dashed", color="#999999", fontsize="11")
        c.node("forecast", "Forecast\n(XGBoost / LightGBM /\nCatBoost / Random Forest)", fillcolor="#E8F5E9", color="#2E7D32")
        c.node("quantile", "Uncertainty\n(quantile regression,\n90% interval)", fillcolor="#E8F5E9", color="#2E7D32")

    dot.node("residual", "Residual\n(actual \u2212 predicted)", fillcolor="#F3E5F5", color="#6A1B9A")
    dot.node("anomaly", "Anomaly Detection\n(residual > 3\u03c3 of\ntraining residuals)", fillcolor="#F3E5F5", color="#6A1B9A")
    dot.node("recommend", "Recommendation Engine\n(rule-based, peak-hour\nshifting suggestions)", fillcolor="#F3E5F5", color="#6A1B9A")

    with dot.subgraph(name="cluster_analysis") as c:
        c.attr(label="Explainability & Validation", style="dashed", color="#999999", fontsize="11")
        c.node("shap", "SHAP\n(feature importance)", fillcolor="#FFFDE7", color="#F9A825")
        c.node("ablation", "Feature Ablation\n(causal impact)", fillcolor="#FFFDE7", color="#F9A825")
        c.node("erroranalysis", "Error Analysis\n(by season/hour/\nweekend/holiday)", fillcolor="#FFFDE7", color="#F9A825")
        c.node("significance", "Statistical\nSignificance (DM test)", fillcolor="#FFFDE7", color="#F9A825")

    dot.node("dashboard", "Interactive Dashboard\n(Streamlit: model selector,\nlive benchmark, SHAP, uncertainty)", fillcolor="#FCE4EC", color="#AD1457")

    dot.edge("uci", "preprocess")
    dot.edge("weather", "merge")
    dot.edge("preprocess", "merge")
    dot.edge("merge", "features")
    dot.edge("features", "forecast")
    dot.edge("features", "quantile")
    dot.edge("forecast", "residual")
    dot.edge("residual", "anomaly")
    dot.edge("anomaly", "recommend")

    dot.edge("forecast", "shap", style="dashed")
    dot.edge("forecast", "ablation", style="dashed")
    dot.edge("residual", "erroranalysis", style="dashed")
    dot.edge("forecast", "significance", style="dashed")

    dot.edge("forecast", "dashboard")
    dot.edge("quantile", "dashboard")
    dot.edge("anomaly", "dashboard")
    dot.edge("recommend", "dashboard")
    dot.edge("shap", "dashboard", style="dashed")

    return dot


if __name__ == "__main__":
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    dot = build_diagram()
    dot.render(str(OUTPUT_DIR / "architecture"), cleanup=True)
    print(f"Saved diagram to {OUTPUT_DIR / 'architecture.png'}")
