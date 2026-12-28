# Activation Compression

Experiments with activation compression in [EleutherAI Pythia-410M](https://huggingface.co/EleutherAI/pythia-410m).

## Local model

The model weights and tokenizer live in `models/pythia-410m/`, which Git ignores.
To download the step 143,000 checkpoint with the Hugging Face CLI, run this from the repository root.

```sh
hf download EleutherAI/pythia-410m \
  --revision bba6a464f54bbf08fc174cfb351d9794d58af21d \
  --include 'model.safetensors' 'config.json' 'tokenizer*.json' 'special_tokens_map.json' \
  --local-dir models/pythia-410m
```

The project uses the [MIT license](LICENSE). The model has its own license on the linked model card.
