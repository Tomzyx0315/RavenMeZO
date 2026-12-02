import pytest
import torch
from llama_pair.apigen.evaluate import generate
from llama_pair.tests.test_pair import toy


@pytest.mark.parametrize('family',['dense','recurrent'])
def test_apigen_cached_and_uncached_generation_agree(family):
    class Tokenizer:
        def decode(self,*args,**kwargs):return 'unfinished'
    torch.set_num_threads(1)
    model=toy(family).eval()
    a=generate(model,[1,3,4],123,-1,Tokenizer(),5)
    b=generate(model,[1,3,4],123,-1,Tokenizer(),5,use_cache=False)
    assert a==b


@pytest.mark.parametrize('family',['dense','recurrent'])
def test_apigen_generation_refuses_silent_context_truncation(family):
    model=toy(family).eval()
    with pytest.raises(ValueError,match='exceeds model context'):
        generate(model,[1,3,4],123,-1,None,100)
