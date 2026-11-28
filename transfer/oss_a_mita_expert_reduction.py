"""Opt-in expert-wise normalization audit for existing WP08 region messages."""

from copy import deepcopy

import torch

from model.research_config import digest
from transfer.g3_training import state_hash
from transfer.region_message_attention import RegionMessageAttention, RegionMessageVCASAHGCN, _timed


BACKEND = "wp08-common-denominator-expert-reduction-v1"


def expert_reduction(shared_logits, shared_values, raw_logits, raw_values):
    """Reduce two nonempty supports with one denominator and no joined value tensor."""
    anchor = torch.maximum(shared_logits.amax(dim=1, keepdim=True), raw_logits.amax(dim=1, keepdim=True))
    shared_weights = (shared_logits - anchor).exp()
    raw_weights = (raw_logits - anchor).exp()
    count = shared_weights.sum(dim=1, keepdim=True) + raw_weights.sum(dim=1, keepdim=True)
    total = shared_weights @ shared_values + (raw_weights[:, :, None] * raw_values).sum(dim=1)
    return total / count


class ExpertReductionAttention(RegionMessageAttention):
    """Leave projections, landmarks, stable ranking and per-query routing untouched."""

    def _routed_attention(self, queries, keys, values, landmarks, expert_ids, compressed):
        if compressed is None:
            return super()._routed_attention(queries, keys, values, landmarks, expert_ids, compressed)
        messages = []
        for chunk in queries.split(self.query_chunk):
            with _timed("scoring"):
                shared_logits = (chunk @ landmarks.T) * self.scale
            with _timed("selection"):
                expert = shared_logits.argmax(dim=1)
            with _timed("gather"):
                selected = expert_ids[expert]
                routed_keys, routed_values = keys[selected], values[selected]
            with _timed("scoring"):
                raw_logits = (chunk[:, None] * routed_keys).sum(dim=-1) * self.scale
            with _timed("mix"):
                messages.append(expert_reduction(shared_logits, compressed, raw_logits, routed_values))
        return torch.cat(messages)

    @classmethod
    def from_original(cls, leaf):
        if type(leaf) is not RegionMessageAttention or leaf.mode != "combined":
            raise ValueError("Exact original combined regional leaf required")
        with torch.random.fork_rng(devices=[]):
            result = cls(leaf.query.in_features, leaf.query.out_features, leaf.mode,
                         leaf.landmark_grid, leaf.top_k, leaf.query_chunk)
        result.to(leaf.query.weight).train(leaf.training)
        result.load_state_dict(leaf.state_dict(), strict=True)
        for name, parameter in leaf.named_parameters():
            result.get_parameter(name).requires_grad_(parameter.requires_grad)
        return result


def audit_identity(model, source_sha256):
    if (type(model) is not RegionMessageVCASAHGCN or model.region_attention is None
            or model.region_attention["mode"] != "combined" or model.training):
        raise ValueError("Frozen original combined region-message model required")
    if (type(source_sha256) is not str or len(source_sha256) != 64
            or any(c not in "0123456789abcdef" for c in source_sha256)):
        raise ValueError("Explicit frozen source SHA-256 required")
    config = model.export_config()
    active = [name for name in ("to_pixels", "to_regions") if getattr(model.backbone.interaction, name) is not None]
    if not active or any(type(getattr(model.backbone.interaction, name)) is not RegionMessageAttention for name in active):
        raise ValueError("A stock, unmodified regional exchange is required")
    return dict(backend=BACKEND, source_sha256=source_sha256, state_sha256=state_hash(model),
                architecture_sha256=digest(config), active_directions=active)


def audit_copy(model, source_sha256, identity, *, expected_sha256):
    """Return an isolated comparison; the stock checkpoint schema remains unchanged."""
    if digest(identity) != expected_sha256 or audit_identity(model, source_sha256) != identity:
        raise ValueError("Frozen opt-in backend, architecture or source identity differs")
    candidate = deepcopy(model)
    for name in identity["active_directions"]:
        leaf = getattr(candidate.backbone.interaction, name)
        setattr(candidate.backbone.interaction, name, ExpertReductionAttention.from_original(leaf))
    if state_hash(candidate) != identity["state_sha256"] or candidate.export_config() != model.export_config():
        raise ValueError("Opt-in comparison changed weights or architecture")
    return candidate
