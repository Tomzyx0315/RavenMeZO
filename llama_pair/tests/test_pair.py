import copy

import pytest
import torch
from torch.nn import functional as F
from transformers import LlamaConfig,LlamaForCausalLM

from llama_pair.model import PairModel
from llama_pair.train import mezo_batch
from llama_pair.evaluate import generate
from raven_mezo.model import FourLoopRaven,make_config
from vendor.raven.raven_modeling_minimal import RavenForCausalLM


def toy(family):
    torch.manual_seed(17)
    if family=='dense':
        cfg=LlamaConfig(hidden_size=16,intermediate_size=32,num_hidden_layers=4,
                        num_attention_heads=4,num_key_value_heads=2,vocab_size=32,
                        max_position_embeddings=64,tie_word_embeddings=False)
        cfg._attn_implementation='sdpa'
        inner=LlamaForCausalLM(cfg)
    else:
        cfg=make_config(dict(n_embd=16,n_heads=4,num_key_value_heads=2,intermediate_size=32,
                            vocab_size=32,padded_vocab_size=32,n_layers_in_prelude=1,
                            n_layers_in_recurrent_block=2,n_layers_in_coda=1,mean_recurrence=4,
                            tie_embeddings=False,max_position_embeddings=64,rope_theta=10000.,qk_bias=False,
                            init_values={'std':0.01,'embed_scale':1.0}))
        inner=FourLoopRaven(RavenForCausalLM(cfg))
    return PairModel(family,inner)


def batch():
    return dict(ids=torch.tensor([[1,3,4,5],[1,7,8,0]]),labels=torch.tensor([[-100,4,5,2],[-100,8,2,-100]]),
                seeds=[12,37],lengths=[4,3])


@pytest.mark.parametrize('family',['dense','recurrent'])
def test_answer_projection_preserves_loss_and_full_gradients(family):
    torch.set_num_threads(1)
    model=toy(family)
    ref=copy.deepcopy(model)
    b=batch()
    a=model(b['ids'],b['seeds'],b['lengths'],b['labels'])
    if family=='dense':
        logits=ref.inner(input_ids=b['ids'],use_cache=False).logits
    else:
        logits=ref.inner(b['ids'],b['seeds'],b['lengths'])
    expected=F.cross_entropy(logits.flatten(0,1),b['labels'].flatten(),ignore_index=-100,reduction='sum')
    torch.testing.assert_close(a,expected)
    a.backward()
    expected.backward()
    for (name,p),(other,q) in zip(model.named_parameters(),ref.named_parameters(),strict=True):
        assert name==other and p.grad is not None and q.grad is not None
        torch.testing.assert_close(p.grad,q.grad,rtol=1e-4,atol=2e-6)


@pytest.mark.parametrize('family',['dense','recurrent'])
def test_global_mezo_direction_independent_of_microbatching(family):
    model=toy(family)
    ref=copy.deepcopy(model)
    b=batch()
    micros=[dict(ids=b['ids'][i:i+1,:n],labels=b['labels'][i:i+1,:n],seeds=[b['seeds'][i]],lengths=[n])
            for i,n in enumerate(b['lengths'])]
    a=mezo_batch(model,micros,0,1e-4,12345,1e-2)
    c=mezo_batch(ref,[b],0,1e-4,12345,1e-2)
    assert a['zo_direction_seed']==c['zo_direction_seed']
    assert abs(a['zo_coefficient']-c['zo_coefficient'])<1e-3
    for p,q in zip(model.parameters(),ref.parameters(),strict=True):
        torch.testing.assert_close(p,q,rtol=1e-4,atol=2e-6)
        assert p.grad is None


@pytest.mark.parametrize('family',['dense','recurrent'])
def test_paired_generation_cache_parity(family):
    class Tokenizer:
        def decode(self,*args,**kwargs):
            return 'no stop'
    model=toy(family).eval()
    a=generate(model,[1,3,4],123,-1,Tokenizer(),5)
    b=generate(model,[1,3,4],123,-1,Tokenizer(),5,use_cache=False)
    assert a==b
