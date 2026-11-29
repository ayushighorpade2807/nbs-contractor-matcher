"""Gradio web app for the NBS Contractor Matcher.

    python app.py            # local link, usually http://127.0.0.1:7860
    python app.py --share    # temporary public link

Uses the model in ./artifacts if it exists; otherwise trains one first (takes a few seconds).
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import gradio as gr  # noqa: E402
import pandas as pd  # noqa: E402

from contractor_matcher import (  # noqa: E402
    load_artifacts,
    prepare_contractors,
    rank_contractors,
    save_artifacts,
    train_and_evaluate,
)
from contractor_matcher.config import ARTIFACT_DIR, JOBTYPE_POOL, LOCATION_POOL, MODEL_FILE, SKILL_POOL  # noqa: E402
from contractor_matcher.model import BASELINE_NAME  # noqa: E402


def load_or_train(artifact_dir: Path = ARTIFACT_DIR):
    if (Path(artifact_dir) / MODEL_FILE).exists():
        return load_artifacts(artifact_dir)
    print("No saved model found, training one now ...")
    result = train_and_evaluate(verbose=False)
    save_artifacts(result, artifact_dir)
    return result.model, result.threshold, result.report, result.contractors


def _fmt(v, spec=".3f"):
    return "n/a" if v is None else format(v, spec)


def model_card_md(report: dict, threshold: float) -> str:
    d, t = report["data"], report["test"]
    rows = "\n".join(
        f"| {name} | {_fmt(m['roc_auc'])} | {_fmt(m['balanced_accuracy'])} | {_fmt(m['recall_reject'])} "
        f"| {_fmt(m['f1_accept'])} | {_fmt(m['brier'])} |"
        for name, m in report["test_by_model"].items())
    cv = "\n".join(f"| {n} | {r['cv_roc_auc_mean']:.3f} ± {r['cv_roc_auc_std']:.3f} |"
                   for n, r in report["cv"].items())
    cm = t["confusion"]
    calib = " · ".join(f"{b['predicted']:.0%} → {b['observed']:.0%}" for b in report["calibration"])
    baseline_f1 = report["test_by_model"][BASELINE_NAME]["f1_accept"]
    return f"""
### Model: {report['chosen_model']}

> **Synthetic data.** No real contractor or acceptance data was available, so the directory
> and the accept/reject labels are generated. These numbers describe performance on that
> synthetic data, not real-world accuracy.

**Data:** {d['contractors']} contractors, {d['job_offers']:,} job offers, {d['accept_rate']:.0%} accepted.
Split **by contractor**: {d['train_contractors']} train, {d['test_contractors']} test,
**{d['contractors_in_both_sets']} in both**.

**How the model was chosen:** 5-fold GroupKFold cross-validation on training contractors.
The simplest model within one standard deviation of the best score is used
(best score: {report['best_cv_model']}).

| Model | CV ROC-AUC |
|---|---|
{cv}

**Test set (contractors the model never saw):**

| Model | ROC-AUC | Balanced acc. | Recall on rejections | F1 (accept) | Brier ↓ |
|---|---|---|---|---|---|
{rows}

The baseline always says "accept". It gets F1 {baseline_f1:.3f} but catches **no** rejections,
which is why F1 alone is not the headline metric.

**Chosen model on the test set:** ROC-AUC {_fmt(t['roc_auc'])}, balanced accuracy {t['balanced_accuracy']:.3f},
caught {cm['tn']} of {cm['tn'] + cm['fp']} rejections and {cm['tp']} of {cm['tp'] + cm['fn']} acceptances.
Decision threshold **{threshold:.2f}**, tuned on cross-validated training predictions for balanced accuracy.

**Calibration (test set):** in each fifth of predictions, average predicted chance → share really accepted:
{calib}

**Limitations:** synthetic labels; only six features; no distance between towns (same
location is yes/no); ratings and availability are a snapshot, not tracked over time.
"""


def build_demo(model, threshold: float, report: dict, contractors: pd.DataFrame) -> gr.Blocks:
    prepared = prepare_contractors(contractors)   # once, not on every search

    def find_matches(skills, extra_skills, location, job_type, top_k, include_unavailable):
        typed = [s for s in (extra_skills or "").split(",") if s.strip()]
        all_skills = list(skills or []) + typed
        try:
            table, messages = rank_contractors(
                model, prepared, all_skills, location or "", job_type or "",
                top_k=int(top_k), include_unavailable=include_unavailable, threshold=threshold)
        except ValueError as err:
            return f"⚠️ {err}", pd.DataFrame()
        note = " ".join(messages)
        if table.empty:
            return f"⚠️ {note} Try other skills, or tick *Include unavailable contractors*.", table
        article = "an" if job_type[0] in "aeiou" else "a"
        summary = (f"**{len(table)} contractors** for {article} {job_type} job in {location.title()}. "
                   f"Ranked by *chance of accepting × skills covered*. "
                   f"*Higher* rejection risk means the model predicts a rejection: a chance below "
                   f"{threshold:.0%}, the cut-off that treats missed rejections and missed acceptances equally.")
        return summary + ("\n\n" + note if note else ""), table

    with gr.Blocks(title="NBS Contractor Matcher") as demo:
        gr.Markdown("# 🔧 NBS Contractor Matcher\nFind contractors for a job and see how likely each is to accept it.")

        with gr.Tab("Find contractors"):
            with gr.Row():
                with gr.Column(scale=1):
                    skills = gr.Dropdown(SKILL_POOL, multiselect=True, value=["bricklaying", "painting"],
                                         label="Required skills")
                    extra = gr.Textbox(label="Other skills (optional, comma-separated)",
                                       placeholder="e.g. electrician, air conditioning")
                    location = gr.Dropdown([loc.title() for loc in LOCATION_POOL], value="Dublin",
                                           label="Job location")
                    job_type = gr.Dropdown(JOBTYPE_POOL, value="maintenance", label="Job type")
                    top_k = gr.Slider(1, 15, value=5, step=1, label="How many contractors")
                    include_unavailable = gr.Checkbox(False, label="Include unavailable contractors")
                    go = gr.Button("Find matches", variant="primary")
                with gr.Column(scale=3):
                    status = gr.Markdown()
                    results = gr.Dataframe(interactive=False, wrap=True)
            inputs = [skills, extra, location, job_type, top_k, include_unavailable]
            go.click(find_matches, inputs, [status, results], api_name="find_matches")
            demo.load(find_matches, inputs, [status, results])

        with gr.Tab("Model card"):
            gr.Markdown(model_card_md(report, threshold))

        with gr.Tab("Contractor directory"):
            gr.Dataframe(contractors, interactive=False, wrap=True)

    return demo


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the NBS Contractor Matcher web app.")
    parser.add_argument("--share", action="store_true", help="create a temporary public link")
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()
    demo = build_demo(*load_or_train())
    demo.launch(share=args.share, server_port=args.port)


if __name__ == "__main__":
    main()
