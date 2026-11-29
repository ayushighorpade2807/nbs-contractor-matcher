"""Gradio web app: select contractors for a job by location, availability and skills.

    python app.py            # local link, usually http://127.0.0.1:7860
    python app.py --share    # temporary public link

Uses the models in ./artifacts if they exist; otherwise trains them first (about a minute).
"""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

import gradio as gr  # noqa: E402
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import Ellipse  # noqa: E402

from contractor_matcher import (  # noqa: E402
    JobRequest,
    load_artifacts,
    load_dataset,
    prepare_contractors,
    save_artifacts,
    select_contractors,
    train_and_evaluate,
)
from contractor_matcher.config import JOBTYPE_POOL, LOCATION_POOL, MODELS_FILE, SKILL_POOL, TOWNS  # noqa: E402
from contractor_matcher.pipeline import BASELINE_NAME  # noqa: E402

DOCS = ROOT / "docs"


def load_or_train(data_dir: Path = ROOT / "data", artifact_dir: Path = ROOT / "artifacts"):
    contractors, offers = load_dataset(data_dir)
    if not (Path(artifact_dir) / MODELS_FILE).exists():
        print("No saved models found, training them now (about a minute) ...")
        save_artifacts(train_and_evaluate(offers, verbose=False), artifact_dir)
    models, thresholds, chosen, report = load_artifacts(artifact_dir)
    return models, thresholds, chosen, report, contractors


# ---------------------------------------------------------------- map
def job_map(prep: pd.DataFrame, candidates: pd.DataFrame | None, top: pd.DataFrame, town: str, radius_km: float):
    """Map of the job, the search radius, contractors that fit and the top picks (numbered)."""
    lat0, lon0 = TOWNS[town]
    km_lat, km_lon = 110.57, 111.32 * np.cos(np.radians(lat0))
    if radius_km <= 150:          # zoom to the search area
        half = max(radius_km * 1.25, 25)
        xlim, ylim = (lon0 - half / km_lon, lon0 + half / km_lon), (lat0 - half / km_lat, lat0 + half / km_lat)
    else:                         # whole country
        xlim, ylim = (-10.4, -5.6), (51.35, 54.6)

    fig, ax = plt.subplots(figsize=(6.4, 6.4))
    ax.scatter(prep["Longitude"], prep["Latitude"], s=8, color="#d6d6d6", label="other contractors")
    if candidates is not None and len(candidates):
        ax.scatter(candidates["Longitude"], candidates["Latitude"], s=22, color="#9ecae1",
                   label="fit the filters")
    if len(top):
        ax.scatter(top["Longitude"], top["Latitude"], s=110, color="#08519c", edgecolor="white", lw=1.5,
                   zorder=4, label="top picks")
        offsets = [(7, 7), (7, -14), (-15, 7), (-15, -14)]
        for rank, (lon, lat) in enumerate(zip(top["Longitude"], top["Latitude"], strict=True), start=1):
            ax.annotate(str(rank), (lon, lat), xytext=offsets[(rank - 1) % 4], textcoords="offset points",
                        fontsize=10, fontweight="bold", color="#08519c", zorder=5,
                        bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.8))
    for name, (lat, lon) in TOWNS.items():
        if xlim[0] < lon < xlim[1] and ylim[0] < lat < ylim[1]:
            ax.annotate(name.title(), (lon, lat), fontsize=8, color="#444", ha="center", va="top",
                        xytext=(0, -16), textcoords="offset points",
                        bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.75))
    ax.scatter([lon0], [lat0], marker="*", s=380, color="#e6550d", edgecolor="white", zorder=6, label="job")
    ax.add_patch(Ellipse((lon0, lat0), width=2 * radius_km / km_lon, height=2 * radius_km / km_lat,
                         fill=False, ls="--", color="#e6550d", lw=1.3))
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_aspect(1 / np.cos(np.radians(lat0)))
    ax.set_xticks([])
    ax.set_yticks([])
    for side in ax.spines.values():
        side.set_color("#dddddd")
    ax.set_title(f"Within {radius_km:.0f} km of {town.title()}", fontsize=11)
    ax.legend(loc="lower left", fontsize=8, framealpha=0.95)
    fig.tight_layout()
    plt.close(fig)
    return fig


# ---------------------------------------------------------------- model card
def _f(v, spec=".3f"):
    return "n/a" if v is None else format(v, spec)


def model_card_md(report: dict, thresholds: dict) -> str:
    d = report["data"]
    cv = "\n".join(f"| {n} | {r['cv_roc_auc_mean']:.3f} ± {r['cv_roc_auc_se']:.3f} |" for n, r in report["cv"].items())
    rows = "\n".join(
        f"| {n} | {_f(m['roc_auc'])} | {_f(m['balanced_accuracy'])} | {_f(m['recall_reject'])} "
        f"| {_f(m['recall_accept'])} | {_f(m['brier'])} |" for n, m in report["test_by_model"].items())
    thr = ", ".join(f"{n}: {t:.2f}" for n, t in thresholds.items())
    base = report["test_by_model"][BASELINE_NAME]
    return f"""
### Default model: {report['chosen_model']}

> **Synthetic data.** The contractors, offers and accept/reject decisions are generated
> (towns and distances are real). These numbers show the method works on that data; they are
> not real-world accuracy.

**Data:** {d['contractors']} contractors, {d['job_offers']:,} job offers, {d['accept_rate']:.0%} accepted.
Split **by contractor**: {d['train_contractors']} train / {d['test_contractors']} test, none in both.

**Features:** {", ".join(report["features"])}.

**Cross-validation** (5-fold GroupKFold, training contractors; mean ± standard error):

| Model | ROC-AUC |
|---|---|
{cv}

Best score: **{report['best_cv_model']}**. Models within one standard error of it are statistically tied:
{", ".join(report["tied_within_1se"])}. The default is the PyTorch network when it is among the tied models
(otherwise the best one). You can switch models in the *Find contractors* tab.

**Test set** ({d['test_offers']:,} offers to {d['test_contractors']} contractors the models never saw):

| Model | ROC-AUC | Balanced acc. | Rejections caught | Acceptances caught | Brier ↓ |
|---|---|---|---|---|---|
{rows}

The baseline always predicts "accept": {base['accuracy']:.0%} accuracy, but it catches **no** rejections,
so accuracy and F1 aren't used to choose the model.

**Likelihood labels.** *High*: at or above the model's tuned threshold ({thr}), so the model
predicts an accept. *Low*: below 50%. *Medium*: in between.
Thresholds maximise balanced accuracy on out-of-fold predictions.

**Note:** {report['note']}

**Limitations:** synthetic decisions; distance is straight-line, not road distance; availability and
ratings are a snapshot; there is no data on price, workload or past jobs with the client.
"""


# ---------------------------------------------------------------- app
def build_demo(models: dict, thresholds: dict, chosen: str, report: dict, contractors: pd.DataFrame) -> gr.Blocks:
    prep = prepare_contractors(contractors)

    def find(skills, extra, town, job_type, max_km, days, only_type, top_k, model_name):
        typed = [s for s in (extra or "").split(",") if s.strip()]
        job = JobRequest(list(skills or []) + typed, town or "", job_type or "", float(max_km), int(days),
                         bool(only_type), int(top_k))
        model_name = model_name if model_name in models else chosen
        try:
            res = select_contractors(models[model_name], prep, job, thresholds[model_name])
        except ValueError as err:
            return f"⚠️ {err}", pd.DataFrame(), None
        note = "\n\n" + " ".join(res.messages) if res.messages else ""
        top = res.candidates.head(int(top_k))
        fig = job_map(prep, res.candidates, top, town.strip().lower(), float(max_km))
        if res.table.empty:
            return f"⚠️ No match.{note}", res.table, fig
        best = res.table.iloc[0]
        free = "free now" if best["Free in (days)"] == 0 else f"free in {best['Free in (days)']} days"
        article = "an" if job_type[0] in "aeiou" else "a"
        n = len(res.candidates)
        summary = (f"### ✅ Recommended: {best['Contractor']}\n"
                   f"{best['Town']}, {best['Km']} km away · {free} · "
                   f"covers {best['Skills match']} of the skills · rating {best['Rating']} · "
                   f"**{best['Chance']} chance of accepting** ({best['Likelihood']})\n\n"
                   f"{n} contractor{'s' if n != 1 else ''} fit {article} {job_type} job in {town.title()} within "
                   f"{max_km:.0f} km and {days} days. Ranked by *chance of accepting × skills covered* "
                   f"using **{model_name}**.{note}")
        return summary, res.table, fig

    with gr.Blocks(title="NBS Contractor Matcher") as demo:
        gr.Markdown("# 🔧 NBS Contractor Matcher\n"
                    "Pick the best contractor for a job by **location**, **availability** and **skills**, "
                    "and see how likely each is to accept. *Synthetic demo data.*")

        with gr.Tab("Find contractors"):
            with gr.Row():
                with gr.Column(scale=1, min_width=280):
                    skills = gr.Dropdown(SKILL_POOL, multiselect=True, value=["plumbing", "tiling"],
                                         label="Required skills")
                    extra = gr.Textbox(label="Other skills (optional, comma-separated)",
                                       placeholder="e.g. electrician, air conditioning")
                    town = gr.Dropdown([t.title() for t in LOCATION_POOL], value="Dublin", label="Job location")
                    job_type = gr.Dropdown(JOBTYPE_POOL, value="repair", label="Job type")
                    max_km = gr.Slider(5, 300, value=60, step=5, label="Maximum distance (km)")
                    days = gr.Slider(0, 30, value=7, step=1, label="Needed within (days)  ·  0 = free now")
                    only_type = gr.Checkbox(False, label="Only contractors who handle this job type")
                    top_k = gr.Slider(1, 15, value=5, step=1, label="How many contractors")
                    model_name = gr.Dropdown(list(models), value=chosen, label="Model")
                    go = gr.Button("Find contractors", variant="primary")
                with gr.Column(scale=3):
                    status = gr.Markdown()
                    results = gr.Dataframe(
                        interactive=False, wrap=True,
                        # one width per column in RESULT_COLUMNS (px)
                        column_widths=[55, 200, 72, 88, 80, 52, 70, 62, 66, 90, 240, 70, 64])
                    job_plot = gr.Plot(label="Map")
            inputs = [skills, extra, town, job_type, max_km, days, only_type, top_k, model_name]
            go.click(find, inputs, [status, results, job_plot], api_name="find")
            demo.load(find, inputs, [status, results, job_plot])

        with gr.Tab("Data insights"):
            gr.Markdown("Exploratory analysis of the job-offer data (see `notebooks/01_eda.ipynb`).")
            for name, caption in [("eda_overview.png", "What drives acceptance"),
                                  ("eda_distance.png", "Distance and availability"),
                                  ("contractor_map.png", "Where the contractors are")]:
                if (DOCS / name).exists():
                    gr.Image(str(DOCS / name), label=caption, show_label=True)

        with gr.Tab("Model card"):
            gr.Markdown(model_card_md(report, thresholds))
            if (DOCS / "model_comparison.png").exists():
                gr.Image(str(DOCS / "model_comparison.png"), label="Model comparison")

        with gr.Tab("Contractor directory"):
            gr.Dataframe(contractors, interactive=False, wrap=True)

    return demo


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the NBS Contractor Matcher web app.")
    parser.add_argument("--share", action="store_true", help="create a temporary public link")
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()
    build_demo(*load_or_train()).launch(share=args.share, server_port=args.port)


if __name__ == "__main__":
    main()
