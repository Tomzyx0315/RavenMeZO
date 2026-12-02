"""Pinned model loading and identical answer-token objectives for both architectures."""
import json
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from transformers import LlamaConfig, LlamaForCausalLM
from transformers.models.llama.modeling_llama import LlamaDecoderLayer

from raven_mezo.model import FourLoopRaven, make_config
from vendor.raven.raven_modeling_minimal import RavenForCausalLM, SandwichBlock

SOURCES = json.loads(Path(__file__).with_name('sources.json').read_text())


class PairModel(nn.Module):
    def __init__(self, family, inner):
        super().__init__()
        self.family = family
        self.inner = inner

    @classmethod
    def load(cls, family, directory):
        from safetensors.torch import load_file
        root = Path(directory)
        verified = json.loads((root/'verified.json').read_text())
        if verified['revision'] != SOURCES[family]['revision'] or verified['model_id'] != SOURCES[family]['model_id']:
            raise ValueError('Model directory is not the pinned verified snapshot')
        values = json.loads((root/'config.json').read_text())
        if family == 'recurrent':
            vendor = Path(__file__).resolve().parents[1]/'vendor/raven'
            for filename in ('raven_config_minimal.py','raven_modeling_minimal.py'):
                if (root/filename).read_bytes() != (vendor/filename).read_bytes():
                    raise ValueError(f'Pinned recurrent source differs from vendored implementation: {filename}')
            shape = tuple(values[k] for k in ('n_layers_in_prelude','n_layers_in_recurrent_block','n_layers_in_coda'))
            if shape != (4,6,4) or values['vocab_size'] != 128256 or values['mean_recurrence'] != 4:
                raise ValueError('Expected pinned (4,6,4) recurrent Llama-3.2')
            raw = RavenForCausalLM(make_config(values))
        elif family == 'dense':
            if values['num_hidden_layers'] != 16 or values['vocab_size'] != 128256 or values['tie_word_embeddings']:
                raise ValueError('Expected pinned 16-layer untied non-recurrent Llama-3.2')
            config = LlamaConfig(**values)
            config._attn_implementation = 'sdpa'
            raw = LlamaForCausalLM(config)
        else:
            raise ValueError(family)
        index = json.loads((root/'model.safetensors.index.json').read_text())['weight_map']
        expected, loaded = set(raw.state_dict()), set()
        for filename in sorted(set(index.values())):
            state = load_file(str(root/filename))
            if loaded.intersection(state):
                raise ValueError('Duplicate keys across weight shards')
            result = raw.load_state_dict(state,strict=False)
            if result.unexpected_keys:
                raise ValueError(result.unexpected_keys)
            loaded.update(state)
            del state
        if loaded != expected:
            raise ValueError(f'Missing weights: {expected-loaded}; extra weights: {loaded-expected}')
        if sum(p.numel() for p in raw.parameters()) != SOURCES[family]['parameters']:
            raise ValueError('Unexpected parameter count')
        inner = FourLoopRaven(raw) if family == 'recurrent' else raw
        return cls(family,inner.float())

    def forward(self, ids, seeds, lengths=None, labels=None):
        if self.family == 'recurrent':
            e, freqs = self.inner.prelude(ids)
            state = self.inner.initial_state(e,seeds,lengths)
            for i in range(4):
                state = self.inner.loop(e,state,freqs,i)
            r = self.inner.raven
            for i, block in enumerate(r.transformer.coda):
                state = block(state,freqs,-i-1,None,None)
            hidden = r.transformer.ln_f(state)
            head = r.lm_head
        else:
            hidden = self.inner.model(input_ids=ids,use_cache=False).last_hidden_state
            head = self.inner.lm_head
        if labels is None:
            return head(hidden)
        # Masked prompt tokens still participate in attention and backpropagation.
        # Only their unused vocabulary projections are omitted.
        active = labels != -100
        logits = head(hidden[active])
        return F.cross_entropy(logits.float(),labels[active],reduction='sum')


def wrap_fsdp(model, device):
    from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
    def policy(module, recurse, nonwrapped_numel):
        if recurse:
            return True
        return isinstance(module,(SandwichBlock,LlamaDecoderLayer,nn.Embedding)) or (
            isinstance(module,nn.Linear) and nonwrapped_numel >= 100_000_000)
    return FSDP(model,auto_wrap_policy=policy,device_id=device,use_orig_params=False,
                backward_prefetch=None,limit_all_gathers=True)


def checkpoint_blocks(model):
    """Recompute individual transformer blocks, preserving full BPTT and state keys."""
    from functools import partial
    from torch.utils.checkpoint import checkpoint
    from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import (
        apply_activation_checkpointing, checkpoint_wrapper, CheckpointImpl)
    def stable_checkpoint(module,*args,**kwargs):
        # Raven increments one shared scalar layer-index tensor in-place in its
        # core loop. Freeze its value before checkpoint saves the call arguments.
        if isinstance(module,SandwichBlock) and len(args)>2 and torch.is_tensor(args[2]):
            args=(*args[:2],int(args[2]),*args[3:])
        return checkpoint(module,*args,use_reentrant=False,**kwargs)
    apply_activation_checkpointing(
        model,
        checkpoint_wrapper_fn=partial(checkpoint_wrapper, checkpoint_impl=CheckpointImpl.NO_REENTRANT,checkpoint_fn=stable_checkpoint),
        check_fn=lambda module:isinstance(module,(SandwichBlock,LlamaDecoderLayer)))
    return model
