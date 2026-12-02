"""Small PyTorch adapters used by attribution algorithms."""

import torch


class ModelWrapper(torch.nn.Module):
    """Expose only classification logits from the complete FLOTO model."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, ct, ecg, demographics, prosthesis_and_location):
        logits, _auxiliary = self.model(
            ct=ct,
            ecg=ecg,
            demographics=demographics,
            prosthesis_and_location=prosthesis_and_location,
        )
        return logits


class ModalityModelWrapper(torch.nn.Module):
    """Classify one raw modality with the other modality already encoded."""

    def __init__(self, model, modality: str):
        super().__init__()
        if modality not in {"ct", "ecg"}:
            raise ValueError(f"Unsupported Integrated Gradients modality: {modality}")
        self.model = model
        self.modality = modality

    def forward(
        self,
        modality_input,
        fixed_modality_features,
        demographics,
        prosthesis_and_location,
    ):
        if self.modality == "ct":
            ct_features = self.model.ct_feature_extractor(modality_input)
            ecg_features = fixed_modality_features
        else:
            ct_features = fixed_modality_features
            ecg_features = self.model.ecg_feature_extractor(modality_input)

        fused, _auxiliary = self.model.fusion_module(
            ct_features,
            ecg_features,
            demographics,
            prosthesis_and_location,
        )
        return self.model.classifier(fused)


class Encoder(torch.nn.Module):
    """Encode CT and ECG while passing tabular inputs through unchanged."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, ct, ecg, demographics, prosthesis_and_location):
        return (
            self.model.ct_feature_extractor(ct),
            self.model.ecg_feature_extractor(ecg),
            demographics,
            prosthesis_and_location,
        )


class FusionEncoder(torch.nn.Module):
    """Encode every input into the feature tuple consumed by fusion."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, ct, ecg, demographics, prosthesis_and_location):
        return self.model.fusion_module.encode_modalities(
            self.model.ct_feature_extractor(ct),
            self.model.ecg_feature_extractor(ecg),
            demographics,
            prosthesis_and_location,
        )


class FusionModelWrapper(torch.nn.Module):
    """Classify a tuple of already encoded modality features."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, ct, ecg, demographics, prosthesis_and_location):
        fused, _auxiliary = self.model.fusion_module.fuse_encoded_modalities(
            ct, ecg, demographics, prosthesis_and_location
        )
        return self.model.classifier(fused)
