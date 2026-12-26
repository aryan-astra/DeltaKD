# How the student learns

**Feature-Aligned Knowledge Distillation for Efficient Instruction-Tuned Large Language Models**

The main model answers a yes/no question about two texts. We freeze Qwen3-0.6B, learn a new classifier for it and physically omit the last eight of 28 transformer blocks at deployment. The teacher shapes which changes to that classifier are cheap to learn. Its hidden vectors and scoring model stay on the training side. A separate experiment does tune weights using LoRA.

## From one pair to two views

A training example is a pair of texts. The student reads a positive question once per order, such as asking whether the two sentences have the same meaning. The teacher reads the original pair with a positive and a complementary negative question. Each prompt requests one word, Yes or No. We read the last position **before** generation. The QQP and MQP question template differs from the sentence template.

For each student layer and source, subtract a centroid estimated from the two training orders. Scale by root mean squared vector norm and by the square root of the number of taps. Concatenate the two 1,024-dimensional vectors from blocks 14 and 20. This gives aligned matrices $X$ and $X_r$ of shape 4,608 by 2,048 for original and reversed orders. Pooled training statistics serve unseen sources. No held-out example determines centering.

Let $M=(X+X_r)/2$ and $D=(X-X_r)/2$. The map from an auxiliary target with one row per training pair to student coefficients is

$$
J=(M^\top M + D^\top D + 0.05 I)^{-1}M^\top .
$$

This solves a ridge regression with half the weight on each order and the same target on both views. The implementation uses linear solves. At inference only the original order is needed.

## Two training signals

Let $s_+$ and $s_-$ be the teacher’s Yes minus No logits on the two instructions. For each source separately, standardize their difference, apply $\tanh(0.75z)$ and remove the source mean. Call that vector $p$. The prior classifier is $w_0=0.25 Jp$.

For the second signal, average the teacher representations over the two complementary questions. Use the outputs of blocks 20 and 25 plus the final normalized output of block 28 for Qwen3-1.7B. Center the target separately in each source, equalize average squared norms by tap and concatenate. Call the resulting matrix $H$. The 4B alternative uses 26, 32 and normalized 36. Define

$$
B = \frac{JH}{\sqrt{\|MJH\|_F^2/n}},\qquad
A = (I+10 BB^\top)/11 .
$$

$B$ selects directions of student variation that help predict the teacher's internal representation. $A$ makes it less expensive to adjust the answer rule along those directions. A matrix with many columns does not by itself imply useful information.

## Learning from the available labels

Let $L$ index the selected labels and let $y_L$ take values $-1,+1$. Use the **deployed** orientation for this small supervised adjustment. Minimize

$$
\|X_L w-y_L\|_2^2 + 2(w-w_0)^\top A^{-1}(w-w_0).
$$

The equivalent small linear system is

$$
w=w_0 + A X_L^\top (X_L A X_L^\top +2I)^{-1}(y_L-X_L w_0).
$$

Equivalently the kernel is a weighted sum of the student's input similarities and the similarities of its predictions of the teacher representations. This identity explains how an auxiliary representation used during training can disappear at inference. A primal-versus-dual test checks the implementation.

The classifier has 2,048 fitted coefficients. The export expands them into four vectors and offsets to fold in the three known source normalizations and one pooled fallback. The readout file does not contain the 470,201,344 backbone parameters that remain in the 20-block model. A positive margin predicts the same meaning. Ties are negative.

## What each control tests

| Arm | Difference from the primary configuration | What it measures |
| --- | --- | --- |
| Matched scores | Replace $H$ by two standardized columns, the difference and sum of the two margins | Do hidden vectors add value with identical prior strength and regularization? |
| Tuned scores | Use score transfer with a 1.5 prior multiplier and 0.5 supervised regularization, selected on development data | Can a stronger score-only solution close the gap? |
| Conditional shuffle | Reassign hidden targets within each source while retaining covariance and specified linear associations | Does example pairing help beyond those associations? |
| Partial features | Remove the projection onto the nuisance columns first | Does a residual signal remain? |
| Reverse student | Keep the teacher prior and use deeper states from the reversed student | Does a larger teacher have an advantage over information inside the student? |
| Same-prompt source swap | Give all models the same two user questions, then cross score and feature sources | Which part of the transfer changes with the model? |
| Gold controls | Fit with known answers, including versions with both orders | How much gain comes from the teacher under that training budget? |
| Rotation controls | Change pairwise similarities while preserving the projected feature spectrum | Is the spectrum itself sufficient to explain the effect? |

The first conditional shuffle uses the span of source intercepts, both margins, the softened target and log length. Within each source it first permutes within 16 bins of the teacher signal. Orthogonal reflections then map the permuted nuisance basis back onto the original one. For a target $H$ and nuisance basis $Q$, the resulting transformation $R$ is orthogonal with $RQ=Q$. This preserves $H^\top H$ and $Q^\top H$. It cannot guarantee that $JRH$ and $JH$ have the same projected geometry. The [second control](SPECTRUM.md) addresses this distinction.

## Fully supervised and adapter references

A separate full-label model penalizes ordering disagreements directly. Using pooled scaling, it minimizes $\|Mw-y\|^2+4\|Dw\|^2+0.025\|w\|^2$. The corresponding ordinary two-order fit uses coefficient 1 on the difference term. The wrong-pairing control matches source and answer class, leaves the original ordinary objective intact and replaces just the additional disagreement penalty by a trace-matched false pairing. These models isolate the value of the constraint and the inference depth. Neither the 25-block nor the 28-block ordered baseline uses teacher knowledge.

The archived adapter objective updates low-rank weights in the student with AdamW and gradient clipping. We replay its four training arms with five seeds. The primary adapter comparison uses the original answer logits. A common supervised classifier read from the internal states is a diagnostic, since a readout can mask or reverse a weight-level result.

## Transferring to multiple choices

This extension uses a separate classifier for each of three datasets. For each prompt, multiply a centered hidden vector by the centered output embedding of each eligible answer letter, component by component. Summing those components at the final layer reconstructs the position-centered letter logit. Earlier taps use the same output directions as a feature construction. Undo the answer rotation before averaging views. The label target for an option among $k$ choices is $(k\mathbb{1}_{\text{correct}}-1)/\sqrt{k-1}$. The supervised sample unit is a complete question. The [choice plan](choice/PLAN.md) specifies controls, label sampling, transfer settings and interpretation.

All these experiments measure classification. They do not demonstrate open-ended reasoning transfer or a general-purpose compressed chat model.
