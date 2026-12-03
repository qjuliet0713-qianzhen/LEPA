# Implementation notes for the camera-ready manuscript

The release is locked to the implementation that produced the reported main
results. The following details should remain explicit when the manuscript and
code are synchronized.

## Graded endpoint evidence

In addition to a pair direction and confidence, the final prompt asks the LLM
for an anomaly score for both endpoints. The implementation aggregates these
confidence-weighted absolute scores, robustly standardizes them with the median
and IQR, clips them to `[-2, 2]`, and adds the resulting unary evidence to the
signed direct, propagated, and anchor contributions before the final node-wise
standardization. This is implemented by `compute_pref_feature` in
`lepa/preferences.py` and controlled by `retain_absolute_scores: true`.

This term was present in the cached runs that produced the final numbers. If
Eq. (10) in the manuscript currently contains only signed pair relations, its
definition or accompanying text should mention the graded unary endpoint term.

## Alignment parameter count

For the 768-dimensional text attributes used in the experiments, the complete
model has 123,651 parameters: 119,170 frozen Stage-I parameters and 4,481
trainable context-deviation alignment parameters. Thus, 123,651 is the total
model size, not the number of parameters optimized in Stage II. The exact
freezing rule is enforced by `freeze_backbone` in `lepa/model.py` and covered by
the release tests.

## Label-free checkpoint guard

The locked configuration uses `contrast_guard_tolerance: 0.15`. A candidate
alignment checkpoint is retained only when its label-free training objective is
acceptable relative to the frozen initialization; anomaly labels are never
consulted. This guard affected the final Cora seed-4 replay and therefore is
part of the reproducible method rather than a development-only option.
