import pytest
import torch

from raven_mezo.model import FourLoopRaven, make_config
from vendor.raven.raven_modeling_minimal import RavenForCausalLM


@pytest.fixture
def model():
    torch.set_num_threads(1)
    torch.manual_seed(8)
    cfg = make_config(dict(n_embd=16, n_heads=4, num_key_value_heads=2,
                           intermediate_size=32, vocab_size=32, padded_vocab_size=32,
                           n_layers_in_prelude=1, n_layers_in_recurrent_block=2, n_layers_in_coda=1,
                           mean_recurrence=4, mean_backprop_depth=8, tie_embeddings=False,
                           max_position_embeddings=64, rope_theta=10000.0, qk_bias=False,
                           init_values={'std': 0.01, 'embed_scale': 1.0},
                           bos_token_id=1, eos_token_id=2, pad_token_id=0))
    return FourLoopRaven(RavenForCausalLM(cfg))


@pytest.fixture
def batch():
    return dict(ids=torch.tensor([[1, 3, 4, 5, 6], [1, 8, 9, 0, 0]]),
                labels=torch.tensor([[-100, -100, 5, 6, 2], [-100, 9, 2, -100, -100]]),
                seeds=[123, 456], lengths=[5, 3])
