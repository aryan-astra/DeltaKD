# ChoiceCheck · supplementary inference

This optional demonstration is separate from the paraphrase classifier. Upload ChoiceCheck.zip to a fresh Colab GPU runtime and run the following two cells.

```python
!unzip -q ChoiceCheck.zip -d /content/answers
%cd /content/answers
from choices import Choices
model = Choices(28)
```

```python
question = "Which object is most useful for seeing in a dark room?"
options = ["a towel", "a lamp", "a bottle", "a notebook", "a ruler"]
print(model.answer(question, options))
print(model.answer(question, options[1:] + options[:1]))
```

Three options select the Social IQa readout, five select CommonsenseQA and eight select QASC. Enter English text and avoid positional answers like “both A and B.” Keep the question, options and prompt within 192 tokens. The demo preserves the supplied order. In the experiment, the initial order was randomized, then rotated one place. Do not assume these settings will work for a different data source. Each call processes the question once and returns several separate decisions from that pass.

- **raw** uses the frozen student's scores for the answer letters.
- **centered** removes the average score per letter estimated on 768 unlabeled training questions for that dataset.
- **aligned** learns with the teacher's hidden features and score prior.
- **matched** uses the same prior and settings with a representation of the two teacher scores per choice.
- **gold** learns only from known answers.

The last three heads come from the first assigned 64-label training draw, seed 61002. Each is a single fitted model. Replace 28 with 20 to try the shortened version. Only the three learned heads exist at that depth. The model file loads the pinned [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B) weights separately. Unused-layer messages are expected. Precision and batch shape can change close decisions.

The archive includes reconstruction differences against every cached first-order validation vector in proof.json. No hidden benchmark or official leaderboard is involved.
