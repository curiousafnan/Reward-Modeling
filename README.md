# Day 59 — Reward modeling (Bradley–Terry)

**What it is:** a model that gives one number (a reward) to a (prompt, answer) pair. It is GPT-2's
transformer with `lm_head` replaced by a 768 → 1 head, read at the **last real token**. It is
trained only on comparisons: P(chosen beats rejected) = σ(r_chosen − r_rejected), loss
−log σ(r_chosen − r_rejected).

**Why it exists:** people disagree on absolute scores (1–10) but agree much more on comparisons.
The reward model turns many "A is better than B" labels into a judge that can score any answer —
the scorer used in RLHF. A single reward means nothing on its own (adding a constant to every
reward leaves the loss unchanged); only differences between answers to the same prompt count.

**What I ran:** GPT-2 124M backbone + linear reward head, full fine-tune, 12 hand-written training
pairs, 4 validation pairs, 3 epochs, lr 2e-5, batch 2, seed 42, CPU. Text format
`Prompt: …\nResponse: …`, right padding, reward at index `attention_mask.sum(1) − 1`.

**The numbers (single seed):**

| Check | Result |
|---|---|
| Step-0 loss | 0.780 (equal rewards would give ln 2 ≈ 0.693) |
| Shift test (+100 on head bias) | loss unchanged — passed |
| Last-token test (alone vs padded) | difference 1e-6 — passed |
| Validation accuracy | 4/4 — weak evidence (1 in 16 by chance) |
| **Length test** (short correct vs long wrong, 4 new prompts) | **1/4** |

Example: "How many days are in a week?" — "Seven." scored −0.32; a long answer claiming ten days
scored +5.09.

**Gotcha — length bias:** in 11 of 12 training pairs and 3 of 4 validation pairs the chosen answer
was longer. The model could score 100% on validation by learning "longer = better", and the length
test suggests it largely did. The one length-test pair it got right (6 × 6) is arithmetic — the only
kind of training pair where chosen and rejected had equal length. Four pairs point to a bias; they
don't prove it. A policy optimized against this judge would learn to write long answers, not correct
ones (reward hacking).

**Prediction vs result:** Step-0 loss: 0.7797, Equal-reward reference: 0.6931

**Tool-assisted:** the notebook was AI-written; I ran it, added the checks from the checklist, and
interpreted the results.

**Next:** balance answer lengths in the pairs (or add long-wrong / short-right pairs) and rerun the
length test.