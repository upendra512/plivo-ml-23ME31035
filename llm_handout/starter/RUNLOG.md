# Run Log

All BPB values below are the recorded experiment results supplied for this submission. Checkpoint inspection confirms that `ckpt.pt` records 2,000 steps, a 2,000-value training-loss curve, and final recorded training loss `1.557923`.

## Run 1 — Baseline

- Hypothesis: establish the starter-model reference score.
- Code changes: none.
- BPB before: not applicable.
- BPB after: 2.3718.
- Conclusion: reference configuration.

## Run 2 — AdamW, weight decay, and gradient clipping

- Hypothesis: decoupled weight decay and bounded gradient norms would improve the limited 2,000-step optimization budget.
- Code changes: replaced Adam with AdamW, added weight decay, and clipped gradient norm at 1.0.
- BPB before: 2.3718.
- BPB after: 2.3531.
- Conclusion: successful; these optimizer changes were retained.

## Run 3 — Weight tying experiment

- Hypothesis: sharing token-embedding and output-projection weights might regularize the small model and reduce parameters.
- Code changes: enabled token/output weight tying for this experiment.
- BPB before: 2.3531.
- BPB after: 2.3962.
- Conclusion: unsuccessful according to the recorded result; the isolated experiment was rejected.

## Run 4 — Learning rate 6e-4

- Hypothesis: a larger learning rate would improve progress within the fixed 2,000-step budget.
- Code changes: changed the learning rate to 6e-4; no tokenizer or architecture redesign was recorded.
- BPB before: 2.3531 (previous retained optimizer result).
- BPB after: 2.2554.
- Conclusion: successful; retained as the next comparison point.

## Run 5 — Learning rate 8e-4

- Hypothesis: a further modest learning-rate increase would improve the 2,000-step result.
- Code changes: changed only the learning rate from 6e-4 to 8e-4.
- BPB before: 2.2554.
- BPB after: 2.2461.
- Conclusion: best recorded result; selected for `ckpt.pt`.

## Final checkpoint facts

- Checkpoint: `ckpt.pt`.
- Recorded steps: 2,000.
- Saved model configuration: byte vocabulary 256, block size 128, 4 layers, 4 heads, embedding width 160, dropout 0.0, and `tie_weights=True`.
- Saved-config parameter count: 1,298,880.
- Selected BPB: 2.2461.
- Final optimizer configuration: AdamW, learning rate 8e-4, weight decay 0.1, gradient clipping 1.0.

The checkpoint configuration is authoritative during evaluation: `evaluate.py` loads the saved configuration fields and therefore enables tied weights for this checkpoint. This is recorded separately from the rejected isolated weight-tying run because the repository does not contain enough experiment metadata to reconcile that history further.
