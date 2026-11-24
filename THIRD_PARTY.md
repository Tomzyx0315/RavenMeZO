# Sources

`vendor/raven/raven_modeling_minimal.py`, `raven_config_minimal.py`, `config.json`,
and `README.md` are unmodified copies from:

- Repository: <https://huggingface.co/smcleish/Recurrent-TinyLlama-3T-train-recurrence-4>
- Revision: `80ae03166c4a3783ae74c8c17226974790a1dd19`
- License declared by the model card: Apache-2.0. Text: `vendor/raven/LICENSE`.
- Original authors: Sean McLeish and collaborators; the modeling code builds on Huginn.
- File SHA-256 values are recorded in `model_source.json`.

Research and implementation references:

- [Retrofitting Recurrence paper](https://arxiv.org/abs/2511.07384)
- [Raven training code, reviewed revision](https://github.com/mcleish7/retrofitting-recurrence/tree/e21042a6f4708b9f1ad2ca1f767948debe5a9289)
- [One terminal loss per sampled depth](https://github.com/mcleish7/retrofitting-recurrence/blob/e21042a6f4708b9f1ad2ca1f767948debe5a9289/train.py#L794)
- [Depth sampler and schedule](https://github.com/mcleish7/retrofitting-recurrence/blob/e21042a6f4708b9f1ad2ca1f767948debe5a9289/train.py#L678)
- [MeZO paper](https://arxiv.org/abs/2305.17333)
- [Official MeZO implementation](https://github.com/princeton-nlp/MeZO)
- [GSM8K dataset](https://huggingface.co/datasets/openai/gsm8k)

The experiment harness in `raven_mezo/` and `tests/` is new code. Model weights and
data are not included in Git. No Nanochat/HybridOp model architecture is substituted.
