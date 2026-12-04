"""Registered warm-up then freeze of the active front-end DomainBN buffers."""

from joint_training import _tree_fingerprint
from model.VCASAHGCN import DomainSpecificBatchNorm2d


AFTER_STEP = 30
CONTROL = 'running'
FROZEN = 'freeze_after_30'
MODES = (CONTROL, FROZEN)
VARIANTS = ('front_bn_synthetic', 'front_bn_real')


def modules(model, domain):
    result = {}
    for index, block in enumerate(model.backbone.CNN_denoise):
        norm = block.norm.norm
        if not isinstance(norm, DomainSpecificBatchNorm2d) or domain not in norm.norms:
            raise ValueError('Expected an active front-end DomainBN trainable branch')
        leaf = norm.norms[domain]
        if not (leaf.track_running_stats and leaf.running_mean is not None and leaf.running_var is not None
                and leaf.num_batches_tracked is not None and leaf.affine
                and leaf.weight.requires_grad and leaf.bias.requires_grad):
            raise ValueError('Expected tracked buffers and trainable front-end affine parameters')
        result[f'backbone.CNN_denoise.{index}.norm.norm.norms.{domain}'] = leaf
    if not result:
        raise ValueError('No front-end DomainBN layers to qualify')
    return result


def frozen(mode, step):
    if mode not in MODES:
        raise ValueError('Unknown registered front-end DomainBN policy')
    return mode == FROZEN and step > AFTER_STEP


def snapshot(targets):
    return {name: {'count': int(norm.num_batches_tracked),
                   'mean': _tree_fingerprint(norm.running_mean.detach().cpu()),
                   'variance': _tree_fingerprint(norm.running_var.detach().cpu())}
            for name, norm in targets.items()}


def observation(mode, step, targets, model):
    freeze = frozen(mode, step)
    expected_eval = set(targets.values()) if freeze else set()
    if {module for module in model.modules() if not module.training} != expected_eval:
        raise ValueError('Front-end DomainBN policy changed another training mode')
    buffers = snapshot(targets)
    if any(row['count'] != (AFTER_STEP if freeze else step) for row in buffers.values()):
        raise ValueError('Front-end DomainBN counter differs from the registered update')
    return {'frozen': freeze, 'buffers': buffers}


def verify(trace, mode, targets):
    anchor = trace[AFTER_STEP - 1]['front_bn']['buffers'] if len(trace) >= AFTER_STEP else None
    for row in trace:
        evidence = row['front_bn']
        step = row['step']
        freeze = frozen(mode, step)
        if (freeze != evidence['frozen'] or set(evidence['buffers']) != set(targets)
                or any(b['count'] != (AFTER_STEP if freeze else step) for b in evidence['buffers'].values())
                or freeze and evidence['buffers'] != anchor):
            raise ValueError('Front-end DomainBN trace differs from the registered switch')
    if trace and trace[-1]['front_bn']['buffers'] != snapshot(targets):
        raise ValueError('Front-end DomainBN buffers differ from the saved update')
    return {'policy': mode, 'switch_after': AFTER_STEP, 'warmup_buffers': anchor,
            'frozen_updates': sum(row['front_bn']['frozen'] for row in trace),
            'final_buffers': snapshot(targets)}
