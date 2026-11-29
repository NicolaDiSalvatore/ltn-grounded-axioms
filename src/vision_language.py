"""
Vision-language model wrapper: SigLIP 2 by default, CLIP as fallback.

SigLIP / SigLIP 2 differ from CLIP in three ways that matter here:
  * scores are independent sigmoid probabilities (multi-label), not a softmax
    over the candidate list — a concept can be present or absent on its own;
  * text must be padded to max_length=64, as during training;
  * the recommended zero-shot prompt is "This is a photo of {label}.".

SigLIP 2 needs transformers >= 4.49. If it cannot be loaded (old transformers,
no network, no cache) the wrapper falls back to VLM_FALLBACK_MODEL (CLIP) and
records why in `fallback_reason`, so outputs are never silently mislabelled.
"""

import logging

import numpy as np

logger = logging.getLogger(__name__)

SIGLIP_TEXT_MAX_LENGTH = 64


def model_kind(model_type):
    """'siglip' for siglip/siglip2 configs, otherwise 'clip'."""
    return "siglip" if "siglip" in (model_type or "").lower() else "clip"


def prompt_for(kind, label):
    label = str(label).replace("_", " ")
    if kind == "siglip":
        return f"This is a photo of {label}."
    article = "an" if label[:1].lower() in "aeiou" else "a"
    return f"a photo of {article} {label}"


def text_padding_kwargs(kind):
    if kind == "siglip":
        return {"padding": "max_length", "max_length": SIGLIP_TEXT_MAX_LENGTH, "truncation": True}
    return {"padding": True, "truncation": True}


def scores_from_logits(kind, logits):
    """Per-label scores: sigmoid for SigLIP (independent), softmax for CLIP."""
    import torch

    logits = torch.as_tensor(logits, dtype=torch.float32)
    return torch.sigmoid(logits) if kind == "siglip" else logits.softmax(dim=-1)


def _as_tensor(features):
    """get_*_features returns a tensor in transformers<5, a ModelOutput later."""
    import torch

    if isinstance(features, torch.Tensor):
        return features
    for attr in ("text_embeds", "image_embeds", "pooler_output"):
        v = getattr(features, attr, None)
        if v is not None:
            return v
    raise TypeError(f"unexpected features type {type(features)!r}")


class VisionLanguageModel:
    def __init__(self, model_name, fallback_model=None, device="cpu"):
        self.device = device
        self.fallback_reason = None
        try:
            self._load(model_name)
        except Exception as e:  # old transformers, offline, missing weights …
            if not fallback_model or fallback_model == model_name:
                raise
            self.fallback_reason = f"{type(e).__name__}: {e}"
            logger.warning(f"Could not load {model_name} ({self.fallback_reason}); "
                           f"falling back to {fallback_model}")
            self._load(fallback_model)

    def _load(self, name):
        from transformers import AutoModel, AutoProcessor

        self.model = AutoModel.from_pretrained(name).to(self.device).eval()
        self.processor = AutoProcessor.from_pretrained(name)
        self.model_name = name
        self.kind = model_kind(getattr(self.model.config, "model_type", ""))

    def encode_text(self, labels, batch_size=64):
        import torch

        out = []
        for i in range(0, len(labels), batch_size):
            prompts = [prompt_for(self.kind, l) for l in labels[i:i + batch_size]]
            inputs = self.processor(text=prompts, return_tensors="pt",
                                    **text_padding_kwargs(self.kind))
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            with torch.no_grad():
                emb = _as_tensor(self.model.get_text_features(**inputs))
            out.append(torch.nn.functional.normalize(emb, dim=-1).cpu().numpy())
        return np.concatenate(out) if out else np.zeros((0, 0), np.float32)

    def zero_shot(self, image, labels, top_k=5):
        """[(label, score)] sorted by score; scores are sigmoid (SigLIP) or softmax (CLIP)."""
        import torch

        prompts = [prompt_for(self.kind, l) for l in labels]
        inputs = self.processor(text=prompts, images=image, return_tensors="pt",
                                **text_padding_kwargs(self.kind))
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        with torch.no_grad():
            logits = self.model(**inputs).logits_per_image[0]
        scores = scores_from_logits(self.kind, logits)
        idx = scores.topk(min(top_k, len(labels))).indices.tolist()
        return [(labels[i], round(float(scores[i]), 4)) for i in idx]

    def describe(self):
        return {"model": self.model_name, "kind": self.kind,
                "fallback_reason": self.fallback_reason}
