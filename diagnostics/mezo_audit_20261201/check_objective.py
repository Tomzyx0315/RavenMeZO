"""Compare answer masking, shifting and token normalization to upstream utils."""
import ast
import copy
import json
from pathlib import Path
import torch
from torch.nn import CrossEntropyLoss
from torch.nn import functional as F
from transformers.modeling_outputs import CausalLMOutputWithPast
from llama_pair.tests.test_pair import toy

torch.set_num_threads(1)
source=Path(__file__).with_name('official_utils.py')
tree=ast.parse(source.read_text())
fn=next(x for x in tree.body if isinstance(x,ast.FunctionDef) and x.name=='forward_wrap_with_option_len')
ns=dict(torch=torch,F=F,CrossEntropyLoss=CrossEntropyLoss,CausalLMOutputWithPast=CausalLMOutputWithPast)
exec(compile(ast.fix_missing_locations(ast.Module(body=[fn],type_ignores=[])),str(source),'exec'),ns)
model=toy('dense').eval();ref=copy.deepcopy(model.inner)
ref.original_forward=ref.forward
ref.config.pad_token_id=0
full_ids=torch.tensor([[1,3,4,5,2],[1,7,8,9,2]])
labels=full_ids[:,1:].clone();labels[0,:-3]=-100;labels[1,:-2]=-100
ours=model(full_ids[:,:-1],[1,2],[4,4],labels)/labels.ne(-100).sum()
official=ns['forward_wrap_with_option_len'](ref,input_ids=full_ids,labels=full_ids,option_len=[3,2],return_dict=True,use_cache=False).loss
ours.backward();official.backward()
diff=max(float((p.grad-q.grad).abs().max()) for p,q in zip(model.inner.parameters(),ref.parameters()))
result=dict(ours=float(ours),official=float(official),loss_abs_difference=abs(float(ours-official)),gradient_max_abs_difference=diff,
            supervised_tokens=int(labels.ne(-100).sum()),answer_lengths=[3,2],status='passed')
torch.testing.assert_close(ours,official)
for p,q in zip(model.inner.parameters(),ref.parameters()):torch.testing.assert_close(p.grad,q.grad,rtol=1e-4,atol=1e-6)
print(json.dumps(result),flush=True)
