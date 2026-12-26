# DeltaKD student run instructions

This folder contains Qwen3-0.6B adapters, two frozen student classifiers and the inference code. Use a Colab GPU. Keep the extracted files together. The pinned base model is required and is downloaded separately. Teacher weights and training data are unnecessary for these commands. The four-layer frozen heads and the selected adapter are different methods.

Use the recorded package versions in runtime.json in a compatible CUDA environment. Run the following in a bash cell from the extracted directory.

```bash
python -c "from huggingface_hub import snapshot_download; from preload import REVISIONS; name,rev=REVISIONS['student']; snapshot_download(name, revision=rev, allow_patterns=['*.json','*.txt','*.safetensors','*.jinja'])"
python demo.py --questions "What is the lifespan of a bee?" "How long do bees live?"
python demo.py "The mayor thanked the artist." "The artist thanked the mayor."
python readouts.py --source qqp "What is the lifespan of a bee?" "How long do bees live?"
```

Use the questions flag for questions about the same information. Omit it for sentence equivalence. For the frozen readouts, choose the source matching the sample (qqp, paws, redis or parade). The limit is 160 tokens including chat formatting. All predictions are binary decisions for short English text. The program prints a label, without a calibrated confidence or a generated explanation. The test results apply to specific data distributions and a single training seed.
