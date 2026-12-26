# DeltaKD · single-pass paraphrase demo

**Feature-Aligned Knowledge Distillation for Efficient Instruction-Tuned Large Language Models**

This research prototype answers a narrow question. Would the two English texts normally convey the same meaning? It returns a signed numerical margin and accepts a pair only when the margin is positive. The margin is not a probability. A wrong acceptance can change meaning. A wrong rejection can miss a valid rewrite. Keep human review for meaningful decisions.

## Run in a fresh Google Colab GPU notebook

The easiest route is the separate self-contained DeltaKD20.ipynb. Upload the notebook to Colab, select a GPU runtime, run the cells and edit the examples. It contains the exact readout files and inference code. It fetches the pinned public Qwen3-0.6B weights on first use. No teacher, old experiment files, request API, training code, or manually uploaded dataset is necessary.

For the command-line version, upload DeltaKD20.zip to your Colab runtime and run the following notebook cells. The paths assume Colab's working directory. Inference requires CUDA. The first load requires network access to Hugging Face.

```python
!unzip -q DeltaKD20.zip -d /content/delta_demo
!python /content/delta_demo/delta.py "Where can I update my address?" "How can I change my address?" --questions
```

To score one pair after another without reloading the model, change into the unpacked folder, import Delta and reuse its instance.

```python
%cd /content/delta_demo
from delta import Delta
model = Delta("delta20")
print(model.predict("The shop opened in June.", "The shop closed in June.", False))
```

The prompt uses a question version for related questions and a sentence version for declarative text. Use the true input source when known. Set `--domain qqp`, `--domain paws` or `--domain redis` for the corresponding evaluation data. Leave it as `other` for unrelated text, so it uses pooled normalization. The Python interface takes `question=True` for question pairs, including QQP. The command-line interface also infers this from `--domain qqp`. The wrapped input must be at most 160 tokens. Excess inputs fail explicitly. Avoid chat markup.

## Available heads

| Value of --head | Blocks | Gold training labels per source | Learning signal |
| --- | ---: | ---: | --- |
| delta20 | 20 | 64 | Primary 1.7B hidden features and score prior |
| delta20_256 | 20 | 256 | Same configuration with more labels |
| large20 | 20 | 64 | Alternative 4B hidden features and score prior |
| gold20 | 20 | 256 | Gold labels and consistency across both text orders |
| ordered25 | 25 | 1,536 | Gold labels and order consistency |
| ordered28 | 28 | 1,536 | Full-depth comparison with the same objective |

All small-budget exports use the first preassigned draw, 61002. A released model is a single fitted classifier. Average results across 32 fits describe training variability. They are not the performance of a vote. The three low-label transfer heads use all 4,608 training pairs and two teacher prompts per pair in training, plus the earlier shared development set. Their installed prediction step runs a single physically shortened model.

The tiny readout files require the frozen base transformer. Versions are recorded in versions.txt as observed on Colab. The PyTorch build depends on the provided CUDA runtime. Avoid blindly replacing the Colab GPU build. With Transformers, warnings about unused output and later layers are expected. Missing or incompatible backbone parameters cause an error. FP16 arithmetic can change borderline decisions with batch shape and hardware. The model cards and license terms of [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B) apply to the separately downloaded weights.

This is a research classifier. It cannot write free-form answers, authenticate equivalence, or decide whether a cached answer is safe to reuse. It has no clinical validation.
