"""Use the released Raven layers unchanged; make all four gradient paths explicit."""
import json
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from vendor.raven.raven_config_minimal import RavenConfig
from vendor.raven.raven_modeling_minimal import RavenForCausalLM

MODEL_ID = "smcleish/Recurrent-TinyLlama-3T-train-recurrence-4"
REVISION = "80ae03166c4a3783ae74c8c17226974790a1dd19"


def make_config(values):
    values = dict(values)
    # Upstream passes this explicitly to PretrainedConfig.
    values.pop("tie_word_embeddings", None)
    return RavenConfig(**values)


class FourLoopRaven(nn.Module):
    loops = 4

    def __init__(self, raven):
        super().__init__()
        self.raven = raven
        if raven.config.test_time_noise != 0:
            raise ValueError("This experiment uses random s0, but no per-loop injected noise.")

    @classmethod
    def load(cls, model_dir=None):
        from huggingface_hub import snapshot_download
        from safetensors.torch import load_file
        if model_dir is None:
            model_dir = snapshot_download(MODEL_ID, revision=REVISION)
        model_dir = Path(model_dir)
        values = json.loads((model_dir / "config.json").read_text())
        shape = tuple(values[k] for k in ("n_layers_in_prelude", "n_layers_in_recurrent_block", "n_layers_in_coda"))
        if shape != (4, 8, 4) or values["n_embd"] != 2048 or values["vocab_size"] != 32000:
            raise ValueError("Expected the released Raven-TinyLlama (4,8,4) checkpoint.")
        model = RavenForCausalLM(make_config(values))
        model.load_state_dict(load_file(str(model_dir / "model.safetensors")), strict=True)
        return cls(model.float())

    def shared_parameters(self):
        t = self.raven.transformer
        return list(t.adapter.parameters()) + list(t.core_block.parameters())

    def prelude(self, ids):
        r = self.raven
        e = r.transformer.wte(ids) * r.emb_scale
        positions = torch.arange(ids.shape[1], device=ids.device).unsqueeze(0)
        freqs = r.rotary_emb(e, positions)
        for i, block in enumerate(r.transformer.prelude):
            e = block(e, freqs, i, None, None)
        return e, freqs

    @torch.no_grad()
    def initial_state(self, e, seeds, lengths=None):
        """Independent per-example states, invariant to microbatching and right padding."""
        if lengths is None:
            lengths = [e.shape[1]] * e.shape[0]
        states = torch.zeros_like(e)
        devices = [e.device.index] if e.is_cuda else []
        for i, (seed, length) in enumerate(zip(seeds, lengths, strict=True)):
            with torch.random.fork_rng(devices=devices):
                torch.manual_seed(seed)
                if e.is_cuda:
                    with torch.cuda.device(e.device):
                        torch.cuda.manual_seed(seed)
                states[i:i+1, :length] = self.raven.initialize_state(e[i:i+1, :length])
        return states

    def loop(self, e, state, freqs, index):
        start = len(self.raven.transformer.prelude) - 1 + index * len(self.raven.transformer.core_block)
        state, _ = self.raven.core_block_forward(
            state, e, freqs, None, None, torch.tensor(start), index)
        return state

    def prefix(self, e, s0, freqs):
        state = s0
        for i in range(3):
            state = self.loop(e, state, freqs, i)
        return state

    def coda(self, state, freqs):
        for i, block in enumerate(self.raven.transformer.coda):
            state = block(state, freqs, -i-1, None, None)
        return self.raven.lm_head(self.raven.transformer.ln_f(state))

    def forward(self, ids, seeds, lengths=None, truncated=False):
        e, freqs = self.prelude(ids)
        s0 = self.initial_state(e, seeds, lengths)
        if truncated:
            with torch.no_grad():
                state = self.prefix(e.detach(), s0, freqs)
        else:
            state = self.prefix(e, s0, freqs)
        return self.coda(self.loop(e, state, freqs, 3), freqs)


def loss_sum(logits, labels):
    """Labels already shifted once by the data collator (Raven's own convention)."""
    return F.cross_entropy(logits.float().flatten(0, 1), labels.flatten(),
                           ignore_index=-100, reduction="sum")
