# Activation Compression

Experiments with activation compression in [GPT-2](https://huggingface.co/openai-community/gpt2) (124M parameters).

## Local model

The model weights and tokenizer live in `models/gpt2/`, which Git ignores.
To download the same checkpoint with the Hugging Face CLI, run this from the repository root.

```sh
hf download openai-community/gpt2 \
  --revision 607a30d783dfa663caf39e06633721c8d4cfcd7e \
  --include 'model.safetensors' 'config.json' 'generation_config.json' \
            'tokenizer.json' 'tokenizer_config.json' 'merges.txt' 'vocab.json' \
  --local-dir models/gpt2
```

With PyTorch and Transformers installed, you can load the local copy offline.

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

path = "models/gpt2"
tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
model = AutoModelForCausalLM.from_pretrained(path, local_files_only=True).eval()
```

The project uses the [MIT license](LICENSE). See the linked model card for GPT-2 licensing details.
