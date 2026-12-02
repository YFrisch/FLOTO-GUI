"""Command-line interface for evaluation and explainability workflows."""

from pathlib import Path

import click
import numpy as np
import pandas as pd
import torch

from floto_gui.resource_paths import resource_path

from .evaluation import (
    evaluate_by_missing_modalities,
    evaluate_single_patient,
    evaluate_standard_test_split,
)
from .integrated_gradients import integrated_gradients_single_patient
from .runtime import prepare_environment
from .shap_values import (
    shap_demo_test_train_data,
    shap_missing_modality,
    shap_modality_importance_single_patient,
    shap_modality_importance_testset,
    shap_patient,
)


def _prepare_context(context, *, use_application_device=True):
    """Load expensive datasets and models only when a command is executed."""
    if "model" in context.obj:
        return

    runtime = prepare_environment(
        context.obj["config_path"],
        use_application_device=use_application_device,
    )
    context.obj.update(
        model=runtime.model,
        df=runtime.demographics,
        ds=runtime.dataset,
        dataset_path=runtime.dataset_path,
        device=runtime.device,
        config=runtime.config,
        ds_test=runtime.test_dataset,
        ds_train=runtime.training_dataset,
        df_train=runtime.training_demographics,
        df_test=runtime.test_demographics,
    )


def _output_path(context, filename):
    """Creates the output directory and returns the full output path."""
    output_dir = context.obj["output_dir"]
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir / filename


def _as_numpy(value):
    """Converts tensors/array-like values to NumPy arrays for saving."""
    if torch.is_tensor(value):
        return value.detach().cpu().numpy()
    return np.asarray(value)


@click.group()
@click.option(
    "--output-dir",
    default="results",
    type=click.Path(file_okay=False, path_type=Path),
    show_default=True,
)
@click.option(
    "--config",
    "config_path",
    envvar="FLOTO_GUI_CONFIG",
    default=resource_path("config/default.yaml"),
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    show_default=True,
)
@click.pass_context
def cli(context, output_dir, config_path):
    """FLOTO evaluation and explainability."""
    context.ensure_object(dict)
    context.obj["output_dir"] = output_dir
    context.obj["config_path"] = config_path


@cli.command("patient")
@click.argument("patient_id")
@click.pass_context
def patient(context, patient_id):
    """Evaluate one patient and save prediction/confidence as CSV."""
    _prepare_context(context)
    try:
        confidence, prediction, ground_truth = evaluate_single_patient(
            context.obj["model"],
            context.obj["ds"],
            context.obj["device"],
            patient_id,
        )
    except ValueError as e:
        raise click.ClickException(str(e)) from e

    output_file = _output_path(context, f"patient_{patient_id}_prediction.csv")
    pd.DataFrame(
        [
            {
                "PatientID": patient_id,
                "Prediction": prediction,
                "Confidence": confidence,
                "Ground truth": ground_truth,
            }
        ]
    ).to_csv(output_file, index=False)

    click.echo(f"Patient: {patient_id}")
    click.echo(f"Prediction: {prediction}")
    click.echo(f"Confidence: {confidence}%")
    click.echo(f"Saved to: {output_file}")


@cli.command("ig")
@click.argument("patient_id")
@click.pass_context
def integrated_gradients(context, patient_id):
    """Run Integrated Gradients for one patient."""
    _prepare_context(context)
    try:
        (
            attr_ct,
            attr_ecg,
            attr_demo,
            attr_pros,
            ct,
            ecg,
            demo,
            pros,
        ) = integrated_gradients_single_patient(
            patient_id,
            context.obj["model"],
            context.obj["ds"],
            context.obj["device"],
        )
    except ValueError as e:
        raise click.ClickException(str(e)) from e

    output_file = _output_path(
        context, f"patient_{patient_id}_integrated_gradients.npz"
    )
    np.savez_compressed(
        output_file,
        attr_ct=_as_numpy(attr_ct),
        attr_ecg=_as_numpy(attr_ecg),
        attr_demo=_as_numpy(attr_demo),
        attr_pros=_as_numpy(attr_pros),
        ct=_as_numpy(ct),
        ecg=_as_numpy(ecg),
        demo=_as_numpy(demo),
        pros=_as_numpy(pros),
    )

    click.echo(f"Integrated Gradients finished for patient {patient_id}")
    click.echo(f"Saved to: {output_file}")


@cli.command("shap")
@click.argument("patient_id")
@click.pass_context
def shap_patient_cli(context, patient_id):
    """Calculate modality-level SHAP importance for one patient."""
    _prepare_context(context, use_application_device=False)
    try:
        shap_values, importance = shap_modality_importance_single_patient(
            context.obj["model"],
            patient_id,
            context.obj["ds"],
            context.obj["device"],
            context.obj["ds_train"],
        )
    except ValueError as e:
        raise click.ClickException(str(e)) from e

    arrays_file = _output_path(context, f"patient_{patient_id}_shap_modalities.npz")
    np.savez_compressed(
        arrays_file,
        shap_ct=_as_numpy(shap_values[0]),
        shap_ecg=_as_numpy(shap_values[1]),
        shap_demo=_as_numpy(shap_values[2]),
        shap_pros=_as_numpy(shap_values[3]),
    )

    importance_file = _output_path(
        context, f"patient_{patient_id}_shap_modality_importance.csv"
    )
    pd.DataFrame(
        [
            {"modality": modality, "importance": float(value)}
            for modality, value in importance.items()
        ]
    ).to_csv(importance_file, index=False)

    click.echo(f"SHAP results for patient {patient_id}")
    for modality, value in importance.items():
        click.echo(f"{modality}: {float(value)}")
    click.echo(f"SHAP arrays saved to: {arrays_file}")
    click.echo(f"Importance saved to: {importance_file}")


@cli.command("shap-raw")
@click.argument("patient_id")
@click.pass_context
def shap_raw_patient_cli(context, patient_id):
    """Calculate SHAP values for one patient and save them as NPZ."""
    _prepare_context(context, use_application_device=False)
    try:
        shap_ct, shap_ecg, shap_demo, shap_pros = shap_patient(
            patient_id,
            context.obj["model"],
            None,
            context.obj["ds"],
            context.obj["device"],
            context.obj["ds_train"],
        )
    except ValueError as e:
        raise click.ClickException(str(e)) from e

    output_file = _output_path(context, f"patient_{patient_id}_shap_raw.npz")
    np.savez_compressed(
        output_file,
        shap_ct=_as_numpy(shap_ct),
        shap_ecg=_as_numpy(shap_ecg),
        shap_demo=_as_numpy(shap_demo),
        shap_pros=_as_numpy(shap_pros),
    )

    click.echo(f"Raw SHAP values finished for patient {patient_id}")
    click.echo(f"Saved to: {output_file}")


@cli.command("shap-demo")
@click.pass_context
def shap_demo_cli(context):
    """Calculate demographic SHAP values for all test patients and save CSV."""
    _prepare_context(context, use_application_device=False)
    rows = shap_demo_test_train_data(
        context.obj["model"],
        context.obj["device"],
        context.obj["config"],
        context.obj["ds_test"],
        context.obj["ds_train"],
    )

    output_file = _output_path(context, "shap_demographics_testset.csv")
    pd.DataFrame(rows).to_csv(output_file, index=False)

    click.echo("Demographic SHAP analysis finished")
    click.echo(f"Saved to: {output_file}")


@cli.command("shap-testset")
@click.pass_context
def shap_testset_cli(context):
    """Calculate mean modality SHAP importance over the test set."""
    _prepare_context(context, use_application_device=False)
    importance = shap_modality_importance_testset(
        context.obj["model"],
        context.obj["device"],
        context.obj["ds_test"],
        context.obj["ds_train"],
    )

    output_file = _output_path(context, "shap_modality_importance_testset.csv")
    pd.DataFrame(
        [
            {"modality": modality, "importance": float(value)}
            for modality, value in importance.items()
        ]
    ).to_csv(output_file, index=False)

    click.echo("Test-set SHAP modality importance finished")
    click.echo(f"Saved to: {output_file}")


@cli.command("shap-missing")
@click.pass_context
def shap_missing_cli(context):
    """Calculate SHAP importance grouped by missing-modality."""
    _prepare_context(context, use_application_device=False)
    results = shap_missing_modality(
        context.obj["model"],
        context.obj["df"],
        context.obj["ds"],
        context.obj["dataset_path"],
        context.obj["device"],
    )

    group_names = ["ct_ecg", "ct_only", "ecg_only", "neither"]
    save_data = {}
    for group_name, group_result in zip(group_names, results, strict=True):
        for modality, values in group_result.items():
            save_data[f"{group_name}_{modality}"] = np.asarray(values)

    output_file = _output_path(context, "shap_missing_modalities.npz")
    # NumPy accepts arbitrary array names, although its stub reserves one keyword.
    np.savez_compressed(output_file, **save_data)  # type: ignore[arg-type]

    click.echo("Missing-modality SHAP analysis finished")
    click.echo(f"Saved to: {output_file}")


@cli.command("evaluate-testset")
@click.pass_context
def evaluate_testset_cli(context):
    """Evaluate the standard test split and save confusion-matrix counts."""
    _prepare_context(context)
    tp, tn, fp, fn = evaluate_standard_test_split(
        context.obj["model"],
        context.obj["ds_test"],
        context.obj["device"],
    )

    output_file = _output_path(context, "evaluation_testset.csv")
    pd.DataFrame([{"TP": tp, "TN": tn, "FP": fp, "FN": fn}]).to_csv(
        output_file, index=False
    )

    click.echo(f"Saved to: {output_file}")


@cli.command("evaluate-missing")
@click.pass_context
def evaluate_missing_cli(context):
    """Evaluate performance for each modality-availability group."""
    _prepare_context(context)
    results = evaluate_by_missing_modalities(
        context.obj["model"],
        context.obj["df"],
        context.obj["ds"],
        context.obj["dataset_path"],
        context.obj["device"],
    )

    output_file = _output_path(context, "evaluation_missing_modalities.csv")
    pd.DataFrame(results).to_csv(output_file, index=False)

    click.echo(f"Saved to: {output_file}")


if __name__ == "__main__":
    cli()
