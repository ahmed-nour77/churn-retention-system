"""
Track all model experiments in MLflow and register the winning model.

What it does
  1. Re-runs the same tuning and comparison as src/train.py.
  2. Logs one MLflow run per model (best hyperparameters + validation and test metrics),
     grouped under a parent run, plus the comparison tables as artifacts.
  3. Refits the winner on train + valid, logs it as a model, registers it as "churn-model"
     in the Model Registry, and gives that version the alias "champion".

Run from the project root (after python src/features.py):
    python src/track_mlflow.py
Then open the MLflow UI:
    mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000
and go to http://127.0.0.1:5000
"""
import ast
import inspect
import json
import re
import tempfile
from datetime import datetime
from pathlib import Path

import mlflow
import mlflow.sklearn
import pandas as pd
from mlflow.models import infer_signature
from mlflow.tracking import MlflowClient

import train
from features import FEATURES, HORIZON_DAYS, TARGET

ROOT = Path(__file__).resolve().parents[1]
TRACKING_URI = "sqlite:///" + (ROOT / "mlflow.db").as_posix()
ARTIFACT_ROOT = (ROOT / "mlruns").as_uri()
EXPERIMENT = "churn-prediction"
REGISTERED_NAME = "churn-model"
MLFLOW_3 = int(mlflow.__version__.split(".")[0]) >= 3


def setup():
    mlflow.set_tracking_uri(TRACKING_URI)
    if mlflow.get_experiment_by_name(EXPERIMENT) is None:
        mlflow.create_experiment(EXPERIMENT, artifact_location=ARTIFACT_ROOT)
    mlflow.set_experiment(EXPERIMENT)


def log_champion(model, signature, example, name_arg):
    """Log and register the model. Newer MLflow saves sklearn models with skops, which refuses
    object types it has not been told are safe. We trained this model ourselves a moment ago in
    this same process, so we trust the types it reports and retry with them."""
    kwargs = dict(sk_model=model, signature=signature, input_example=example,
                  registered_model_name=REGISTERED_NAME, **name_arg)
    if "skops_trusted_types" not in inspect.signature(mlflow.sklearn.log_model).parameters:
        return mlflow.sklearn.log_model(**kwargs)          # older MLflow: plain pickle
    trusted = ["numpy.dtype", "sklearn.tree._tree.Tree"]
    for _ in range(3):
        try:
            return mlflow.sklearn.log_model(skops_trusted_types=trusted, **kwargs)
        except Exception as err:                              # noqa: BLE001
            found = re.search(r"Untrusted types found in the file: (\[[^\]]*\])", str(err))
            if not found:
                raise
            extra = [t for t in ast.literal_eval(found.group(1)) if t not in trusted]
            if not extra:
                raise
            print(f"  trusting our own model's types: {extra}")
            trusted += extra
    raise RuntimeError("Could not log the model with skops")


def numeric_metrics(row, prefixes=("valid_", "test_")):
    return {k: float(v) for k, v in row.items()
            if k.startswith(prefixes) and pd.notna(v) and isinstance(v, (int, float))}


def main():
    setup()
    sets = train.load_sets()
    tr, va = sets["train"], sets["valid"]
    print("Tuning and comparing models (about 3 minutes)...")
    comparison, tuning_log, fitted = train.tune_and_compare(sets, verbose=True)
    winner = comparison.iloc[0]["model"]

    run_name = f"model-comparison-{datetime.now():%Y-%m-%d-%H%M}"
    with mlflow.start_run(run_name=run_name) as parent:
        mlflow.set_tags({"stage": "comparison", "selection_metric": "valid_pr_auc", "winner": winner})
        mlflow.log_params({"train_rows": len(tr), "valid_rows": len(va), "test_rows": len(sets["test"]),
                           "train_snapshots": tr["snapshot_date"].nunique(), "horizon_days": HORIZON_DAYS,
                           "n_features": len(FEATURES), "train_churn_rate": round(tr[TARGET].mean(), 4)})
        with tempfile.TemporaryDirectory() as tmp:
            comparison.to_csv(Path(tmp) / "model_comparison.csv", index=False)
            tuning_log.to_csv(Path(tmp) / "tuning_log.csv", index=False)
            mlflow.log_artifacts(tmp, artifact_path="tables")
        for fig in ["10_model_comparison.png", "11_roc_pr_curves.png", "14_feature_importance.png"]:
            path = ROOT / "reports" / "figures" / fig
            if path.exists():
                mlflow.log_artifact(str(path), artifact_path="figures")

        # ---- one child run per model
        for _, row in comparison.iterrows():
            with mlflow.start_run(run_name=row["model"], nested=True):
                params = json.loads(row["best_params"])
                mlflow.log_params({k.replace("estimator__", "svc_"): v for k, v in params.items()})
                mlflow.log_params({"train_rows_used": int(row["train_rows"])})
                mlflow.log_metrics(numeric_metrics(row))
                mlflow.log_metric("train_seconds", float(row["train_seconds"]))
                grid = tuning_log[tuning_log["model"] == row["model"]]
                mlflow.log_metric("grid_size", len(grid))
                mlflow.set_tags({"model_type": row["model"], "is_winner": str(row["model"] == winner)})
                print(f"  logged {row['model']}")

        # ---- champion: refit on train + valid and register
        model, params, scale, max_rows, thr = fitted[winner]
        pos_weight = (tr[TARGET] == 0).sum() / (tr[TARGET] == 1).sum()
        est = train.candidates(pos_weight)[winner][0]
        full = train.sample(pd.concat([tr, va]), max_rows)
        final = train.make_model(est, scale, params).fit(full[FEATURES], full[TARGET])

        with mlflow.start_run(run_name=f"champion-{winner}", nested=True) as champ:
            mlflow.set_tags({"stage": "champion", "model_type": winner})
            mlflow.log_params({k.replace("estimator__", "svc_"): v for k, v in params.items()})
            mlflow.log_params({"decision_threshold": round(thr, 4), "refit_on": "train+valid",
                               "refit_rows": len(full)})
            win_row = comparison[comparison["model"] == winner].iloc[0]
            mlflow.log_metrics(numeric_metrics(win_row))

            example = full[FEATURES].dropna().head(5)
            ints = example.select_dtypes("integer").columns
            example = example.astype({c: float for c in ints})   # integer columns can't hold missing values
            signature = infer_signature(example, final.predict_proba(example)[:, 1])
            name_arg = {"name": "model"} if MLFLOW_3 else {"artifact_path": "model"}
            log_champion(final, signature, example, name_arg)
            champ_id = champ.info.run_id

    # ---- point the "champion" alias at the newest version
    client = MlflowClient()
    versions = client.search_model_versions(f"name='{REGISTERED_NAME}'")
    latest = max(versions, key=lambda v: int(v.version))
    client.set_registered_model_alias(REGISTERED_NAME, "champion", latest.version)
    client.set_model_version_tag(REGISTERED_NAME, latest.version, "model_type", winner)
    client.set_model_version_tag(REGISTERED_NAME, latest.version, "decision_threshold", f"{thr:.4f}")
    client.update_registered_model(REGISTERED_NAME, description=(
        "Predicts the probability that an active subscription customer cancels in the next 90 days. "
        "Trained on quarterly snapshots; selected on validation PR-AUC."))

    print(f"\nWinner: {winner}  (parent run {parent.info.run_id}, champion run {champ_id})")
    print(f"Registered '{REGISTERED_NAME}' version {latest.version} with alias 'champion'")
    print("\nOpen the MLflow UI with:")
    print("  mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000")
    print("  then go to http://127.0.0.1:5000")


if __name__ == "__main__":
    main()
