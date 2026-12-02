from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import shap
import torch

from floto_gui.config import ConfigurationError
from floto_gui.explainability import analysis
from floto_gui.explainability import integrated_gradients as gradients_module
from floto_gui.explainability import runtime as runtime_module
from floto_gui.explainability import shap_values as shap_module


def test_result_interpreter():
    logits_above = torch.tensor([2.0])
    logits_below = torch.tensor([-2.0])
    logits_exact = torch.tensor([0.0])

    assert analysis.result_interpreter(logits_above) == 1
    assert analysis.result_interpreter(logits_below) == 0
    assert analysis.result_interpreter(logits_exact) == 1


def test_load_config_reads_yaml(tmp_path):
    config_file = tmp_path / "config.yaml"
    config_file.write_text(
        "path:\n  dataset_path: /some/path\nprosthesis_names:\n  - A\n  - B\n"
    )
    config = analysis.load_config(config_file)

    config_file_empty = tmp_path / "empty.yaml"
    config_file_empty.write_text("")

    assert config["path"]["dataset_path"] == "/some/path"
    assert config["prosthesis_names"] == ["A", "B"]
    with pytest.raises(ConfigurationError):
        analysis.load_config(config_file_empty)


class FakeDataset:
    def __init__(self, records):
        self._records = records
        self.patient_ids = pd.Series([r[0] for r in records])

    def __len__(self):
        return len(self._records)

    def __getitem__(self, i):
        _pid, d, meta, y = self._records[i]
        return (d, meta), y


def make_ds(patient_ids, y_values):
    records = []
    for pid, y in zip(patient_ids, y_values, strict=True):
        d = {
            "ct": torch.zeros(2),
            "ecg": torch.zeros(2),
            "prosthesis_and_location": torch.zeros(2),
        }
        meta = torch.zeros(2)
        records.append((pid, d, meta, y))
    return FakeDataset(records)


def patch_path_exists(monkeypatch, modality_by_patient):
    def fake_exists(self):
        pid, sub = self.parts[-2], self.parts[-1]
        return modality_by_patient.get(pid, {}).get(sub, False)

    monkeypatch.setattr(Path, "exists", fake_exists)


class FakeRawModel:
    def __init__(self, logits_sequence):
        self._logits = list(logits_sequence)
        self._i = 0

    def __call__(self, ct, ecg, demographics, prosthesis_and_location):
        logits = self._logits[self._i]
        self._i += 1
        return logits, None


class FakeWrapper:
    def __init__(self, model=None):
        self.model = model

    def eval(self):
        return self

    def to(self, device):
        return self

    def __call__(self, *inputs, **kwargs):
        values = inputs or tuple(kwargs.values())
        logits = sum(value.sum() for value in values).reshape(1)
        return logits, None


class FakeEncoder:
    def __init__(self, model):
        pass

    def eval(self):
        return self

    def to(self, device):
        return self

    def __call__(self, ct, ecg, demo, pros):
        return (ct, ecg, demo, pros)


def make_fake_explainer(shap_values_return):
    class FakeExplainer:
        def __init__(self, model, background):
            self.model = model
            self.background = background

        def shap_values(self, inputs, **_kwargs):
            return shap_values_return

    return FakeExplainer


def test_evaluate_by_missing_modalities(monkeypatch):
    modality_by_patient = {
        "P1": {"pre_ecg": True, "aortic_root_roi": True},
        "P2": {"pre_ecg": True, "aortic_root_roi": False},
        "P3": {"pre_ecg": False, "aortic_root_roi": True},
        "P4": {"pre_ecg": False, "aortic_root_roi": False},
    }
    patch_path_exists(monkeypatch, modality_by_patient)

    df = pd.DataFrame({"PatientID": ["P1", "P2", "P3", "P4"]})
    ds = make_ds(["P1", "P2", "P3", "P4"], y_values=[1, 0, 0, 1])

    logits_sequence = [
        torch.tensor([2.0]),
        torch.tensor([2.0]),
        torch.tensor([-2.0]),
        torch.tensor([-2.0]),
    ]
    model = FakeRawModel(logits_sequence)

    results = analysis.evaluate_by_missing_modalities(
        model, df, ds, Path("/fake/dataset"), "cpu"
    )
    by_group = {r["group"]: r for r in results}

    assert by_group["ct_ecg"]["TP"] == 1
    assert by_group["ct_only"]["FP"] == 1
    assert by_group["ecg_only"]["TN"] == 1
    assert by_group["neither"]["FN"] == 1
    for g in ("ct_ecg", "ct_only", "ecg_only", "neither"):
        assert by_group[g]["n_patients"] == 1


def test_evaluate_standard_test_split(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)

    ds_test = make_ds(["P1", "P2"], y_values=[1, 0])

    logits_sequence = [torch.tensor([2.0]), torch.tensor([-2.0])]
    model = FakeRawModel(logits_sequence)

    tp, tn, fp, fn = analysis.evaluate_standard_test_split(model, ds_test, "cpu")

    assert (tp, tn, fp, fn) == (1, 1, 0, 0)


class FakeIntegratedGradients:
    def __init__(self, model):
        self.model = model

    def attribute(
        self, inputs, baselines, n_steps, return_convergence_delta, internal_batch_size
    ):
        attributions = tuple(torch.ones_like(x) for x in inputs)
        delta = torch.tensor([0.001])
        return attributions, delta


class FakeModalityIntegratedGradients:
    calls = []

    def __init__(self, model):
        self.model = model

    def attribute(
        self,
        inputs,
        baselines,
        additional_forward_args,
        n_steps,
        return_convergence_delta,
        internal_batch_size,
    ):
        self.calls.append(
            {
                "inputs": inputs,
                "baselines": baselines,
                "additional_forward_args": additional_forward_args,
                "steps": n_steps,
            }
        )
        return torch.ones_like(inputs), torch.tensor([0.001])


def test_integrated_gradients_single_patient(monkeypatch):
    monkeypatch.setattr(
        gradients_module, "IntegratedGradients", FakeIntegratedGradients
    )

    d = {
        "ct": torch.zeros(1, 2, 16, 16),
        "ecg": torch.ones(4),
        "prosthesis_and_location": torch.zeros(3),
    }
    ds = FakeDataset([("P1", d, torch.zeros(5), 1)])
    model = FakeWrapper()

    (
        attr_ct,
        attr_ecg,
        attr_demo,
        attr_pros,
        ct_np,
        ecg_np,
        demo_np,
        pros_np,
    ) = analysis.integrated_gradients_single_patient("P1", model, ds, "cpu")

    assert attr_ct.shape == (2, 16, 16)
    assert ct_np.shape == (2, 16, 16)
    assert attr_ecg.shape == (4,)
    assert ecg_np.shape == (4,)
    assert attr_demo.shape == (5,)
    assert demo_np.shape == (5,)
    assert attr_pros.shape == (3,)
    assert pros_np.shape == (3,)

    output = gradients_module.integrated_gradients_single_patient_with_logits(
        "P1", model, ds, "cpu"
    )
    assert output.baseline_logit == 0.0
    assert output.patient_logit == 4.0
    assert output.convergence_delta == pytest.approx(0.001)


class FakeModalityModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.ct_grad_enabled = []
        self.ecg_grad_enabled = []
        self.ct_feature_extractor = self._ct_features
        self.ecg_feature_extractor = self._ecg_features
        self.fusion_module = lambda ct, ecg, demo, pros: (
            ct.mean(dim=tuple(range(1, ct.ndim)))[:, None]
            + ecg.mean(dim=tuple(range(1, ecg.ndim)))[:, None]
            + demo.mean(dim=1, keepdim=True)
            + pros.mean(dim=1, keepdim=True),
            {},
        )
        self.classifier = torch.nn.Identity()

    def _ct_features(self, value):
        self.ct_grad_enabled.append(torch.is_grad_enabled())
        return value

    def _ecg_features(self, value):
        self.ecg_grad_enabled.append(torch.is_grad_enabled())
        return value


@pytest.mark.parametrize(
    ("modality", "expected_shape", "fixed_encoder_calls", "requested_encoder_calls"),
    [
        ("ct", (2, 16, 16), [False], []),
        ("ecg", (4,), [False], []),
    ],
)
def test_integrated_gradients_are_modality_specific(
    monkeypatch,
    modality,
    expected_shape,
    fixed_encoder_calls,
    requested_encoder_calls,
):
    FakeModalityIntegratedGradients.calls = []
    monkeypatch.setattr(
        gradients_module, "IntegratedGradients", FakeModalityIntegratedGradients
    )
    data = {
        "ct": torch.arange(512, dtype=torch.float32).reshape(1, 2, 16, 16),
        "ecg": torch.zeros(4),
        "prosthesis_and_location": torch.zeros(3),
    }
    dataset = FakeDataset([("P1", data, torch.zeros(5), 1)])
    model = FakeModalityModel()

    result = gradients_module.integrated_gradients_modality_single_patient(
        "P1",
        model,
        dataset,
        "cpu",
        modality,
        prosthesis_input=torch.ones(3),
        steps=17,
    )

    call = FakeModalityIntegratedGradients.calls[0]
    assert result.attribution.shape == expected_shape
    assert result.values.shape == expected_shape
    assert call["inputs"].requires_grad
    assert call["steps"] == 17
    assert not any(value.requires_grad for value in call["additional_forward_args"])
    assert torch.equal(call["additional_forward_args"][2], torch.ones(1, 3))
    if modality == "ct":
        assert model.ecg_grad_enabled == fixed_encoder_calls
        assert model.ct_grad_enabled == requested_encoder_calls
        assert not torch.equal(call["baselines"], call["inputs"])
    else:
        assert model.ct_grad_enabled == fixed_encoder_calls
        assert model.ecg_grad_enabled == requested_encoder_calls
        assert torch.count_nonzero(call["baselines"]) == 0


def test_shap_demo_test_train_data(monkeypatch):
    monkeypatch.setattr(shap_module, "Encoder", FakeEncoder)
    monkeypatch.setattr(shap_module, "EncodedFusionModel", FakeWrapper)

    demo_shap = np.array([[1.0, 2.0, 3.0]])
    shap_values_return = [
        np.zeros((1, 2)),
        np.zeros((1, 2)),
        demo_shap,
        np.zeros((1, 2)),
    ]
    monkeypatch.setattr(shap, "DeepExplainer", make_fake_explainer(shap_values_return))

    ds_test = make_ds(["P1", "P2"], y_values=[1, 0])
    ds_train = make_ds(["P1", "P2"], y_values=[1, 0])
    model = FakeWrapper()
    conf = {"demographics": ["age", "weight", "height"]}

    rows = analysis.shap_demo_test_train_data(model, "cpu", conf, ds_test, ds_train)

    assert len(rows) == 2
    assert rows[0]["PatientID"] == "P1"
    assert rows[0]["label"] == 1
    assert rows[0]["age"] == 1.0
    assert rows[0]["weight"] == 2.0
    assert rows[0]["height"] == 3.0


def test_shap_modality_importance_testset(monkeypatch):
    monkeypatch.setattr(shap_module, "FusionEncoder", FakeEncoder)
    monkeypatch.setattr(shap_module, "FusionModelWrapper", FakeWrapper)

    shap_values_return = [
        np.array([2.0, 4.0]),
        np.array([-3.0]),
        np.array([5.0]),
        np.array([-1.0, -1.0]),
    ]
    monkeypatch.setattr(shap, "DeepExplainer", make_fake_explainer(shap_values_return))

    ds_test = make_ds(["P1", "P2"], y_values=[1, 0])
    ds_train = make_ds(["P1", "P2"], y_values=[1, 0])
    model = FakeWrapper()

    result = analysis.shap_modality_importance_testset(model, "cpu", ds_test, ds_train)

    assert result == {"CT": 6.0, "ECG": 3.0, "Demographics": 5.0, "Prosthesis": 2.0}


def test_shap_modality_importance_single_patient(monkeypatch):
    monkeypatch.setattr(shap_module, "FusionEncoder", FakeEncoder)
    monkeypatch.setattr(shap_module, "FusionModelWrapper", FakeWrapper)

    shap_values_return = [
        np.array([1.0, -1.0]),
        np.array([2.0]),
        np.array([-3.0, 3.0, 3.0]),
        np.array([4.0]),
    ]
    monkeypatch.setattr(shap, "DeepExplainer", make_fake_explainer(shap_values_return))

    ds = make_ds(["P1"], y_values=[1])
    ds_train = make_ds(["P1"], y_values=[1])
    model = FakeWrapper()

    _shap_values, modal_importance_sum = (
        analysis.shap_modality_importance_single_patient(
            model, "P1", ds, "cpu", ds_train
        )
    )

    assert modal_importance_sum == {
        "CT": 2.0,
        "ECG": 2.0,
        "Demographics": 9.0,
        "Prosthesis": 4.0,
    }


def test_shap_missing_modality(monkeypatch):
    modality_by_patient = {
        "P1": {"pre_ecg": True, "aortic_root_roi": True},
        "P2": {"pre_ecg": False, "aortic_root_roi": True},
        "P3": {"pre_ecg": True, "aortic_root_roi": False},
        "P4": {"pre_ecg": False, "aortic_root_roi": False},
    }
    patch_path_exists(monkeypatch, modality_by_patient)
    monkeypatch.setattr(shap_module, "FusionEncoder", FakeEncoder)
    monkeypatch.setattr(shap_module, "FusionModelWrapper", FakeWrapper)

    shap_values_return = [
        np.array([1.0]),
        np.array([1.0]),
        np.array([1.0]),
        np.array([1.0]),
    ]
    monkeypatch.setattr(shap, "DeepExplainer", make_fake_explainer(shap_values_return))

    df = pd.DataFrame({"PatientID": ["P1", "P2", "P3", "P4"]})
    ds = make_ds(["P1", "P2", "P3", "P4"], y_values=[1, 0, 1, 0])
    model = FakeWrapper()

    result = analysis.shap_missing_modality(model, df, ds, Path("/fake/dataset"), "cpu")

    assert len(result) == 4
    for group_result in result:
        assert set(group_result.keys()) == {"CT", "ECG", "Demographics", "Prosthesis"}
    assert len(result[0]["CT"]) == 1


def test_prepare_environment(tmp_path, monkeypatch):
    config_file = tmp_path / "config.yaml"
    config_file.write_text("prosthesis_names:\n  - ProsA\n")
    dataset_dir = tmp_path / "dataset"
    split_settings = []

    class FakeModelLoader:
        def __init__(self, config, prepare_evaluation_splits=False):
            split_settings.append(prepare_evaluation_splits)
            self.config = config
            self.demographics = pd.DataFrame({"PatientID": ["P1", "P2"]})
            self.dataset = "all"
            self.dataset_path = dataset_dir
            self.test_dataset = "test"
            self.training_dataset = "train"
            self.training_demographics = "train-df"
            self.test_demographics = "test-df"

        def load_model(self):
            return FakeWrapper()

    monkeypatch.setattr(runtime_module, "ModelLoader", FakeModelLoader)
    monkeypatch.setattr(
        runtime_module,
        "select_application_device",
        lambda config: torch.device("cpu"),
    )

    (
        _model,
        df,
        _ds,
        dataset_path,
        device,
        config,
        _ds_test,
        _ds_train,
        _df_train,
        _df_test,
    ) = analysis.prepare_environment(str(config_file))

    assert device == torch.device("cpu")
    assert dataset_path == Path(str(dataset_dir))
    assert df.PatientID.tolist() == ["P1", "P2"]
    assert config["prosthesis_names"] == ["ProsA"]
    assert split_settings == [True]
