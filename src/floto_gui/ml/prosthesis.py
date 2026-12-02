"""Prosthesis embedding boundary.

Keeping text embedding behind this protocol allows deployments to replace
DistilBERT without changing the dataset or prediction workflow.
"""

from typing import Protocol

import torch
from transformers import DistilBertModel, DistilBertTokenizer


class ProsthesisEncoder(Protocol):
    """Converts prosthesis metadata into the model's embedding vector."""

    def __call__(self, name: str, size: float) -> torch.Tensor: ...


class TransformerProsthesisEncoder:
    """DistilBERT implementation of the prosthesis embedding boundary."""

    def __init__(
        self,
        location: str = "Heidelberg",
        model_name: str = "distilbert-base-uncased",
        device: str | torch.device = "cpu",
    ) -> None:
        self.location = location
        self.device = torch.device(device)
        self.tokenizer = DistilBertTokenizer.from_pretrained(model_name)
        self.model = DistilBertModel.from_pretrained(model_name).to(self.device).eval()

    @torch.no_grad()
    def __call__(self, name: str, size: float) -> torch.Tensor:
        text = f"The patient receives a {name} with size {size} mm in {self.location}"
        inputs = self.tokenizer(
            text, return_tensors="pt", padding=True, truncation=True
        )
        inputs = {key: value.to(self.device) for key, value in inputs.items()}
        outputs = self.model(**inputs)
        return outputs.last_hidden_state.mean(dim=1)[0].detach().cpu()
