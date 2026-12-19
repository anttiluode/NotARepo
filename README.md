# Cross-model causal-response transport — v3

v2's boundary finding worked. Its **map** did not. v3 changes only the map and
adds the control that decides how to read a null.

## What v2 established (keep this)

Run `20261219` on Qwen3-1.7B → SmolLM2-1.7B, boundaries found behaviourally on
validation families the pulse was never fitted on:

| | executes (own pulse peak) | hands over (change carries donor's answer) | gap |
|---|---|---|---|
| Qwen3-1.7B (28 blocks) | B18, depth 0.643 | B21, depth 0.750 | 3 blocks |
| SmolLM2-1.7B (24 blocks) | B16, depth 0.667 | B19, depth 0.792 | 3 blocks |

Qwen's window reproduces your existing B17–21 result without being told it.
SmolLM2 — different corpus, different tokenizer, Llama family — shows the same
two-stage shape at nearly the same fractional depth, with the same 3-block gap.
Both hand-over curves are sharp (0% → 100% in one or two blocks).

**Caveat before this is a claim:** 8 validation items, one family, one seed.
Run `--seed 1..5` and widen the validation split before quoting it.

## What was broken

The rotation. `standardized R² = −4.2` — worse than predicting the mean. Two
causes, both fixed or exposed here:

1. **Wrong objective.** v2 fitted the rotation in raw coordinates, where a few
   massive residual dimensions dominate the least-squares error. `raw R² 0.94`
   was those dimensions alone. → `--map whitened` (now the default) fits the
   same rotation on z-scored coordinates, so every dimension counts.
2. **Too few anchors.** 1015 word positions for a 2048×2048 map is
   under-determined. → `--calib-file`, or `--map ridge --rank 256`, which is
   your own reduced-rank ridge from `experiment.py` and is well-posed at this
   anchor count.

`--map procrustes` reproduces v2's behaviour if you want the comparison.

## The new gate: does the map carry nouns?

Your bridges track says concepts transport across models (Finnish↔English
46–55%, Qwen→SDXL 93–100%). So before asking a map to carry an *operation*,
ask it to carry a *noun*: 40 concrete words, concept direction = state minus
the mean, transported, injected into a neutral frame in the recipient,
retrieval by induced log-probability change among the 40 candidates. Your
Finnish–English protocol exactly. Chance 2.5%.

| noun control | verdict |
|---|---|
| transported ≫ shuffled, untransported | the map works; now the operation result means something |
| transported ≈ shuffled | the map is broken; **any** operation null is uninformative |
| nouns transport, operation does not | **that is the real result** — the keys are shared, the verbs are not |

The third row is the outcome worth having. It cannot be claimed without the
first column.

## Run

```
python3.13 crossmodel.py --map whitened
python3.13 crossmodel.py --map ridge --rank 256
```

With a real calibration corpus (the thing most likely to matter):

```
python3.13 makecalib.py
python3.13 crossmodel.py --calib-file calib.txt --map whitened
```

`makecalib.py` pulls wikitext-2 via `datasets` (`pip install datasets`), or
takes your own text with `--from-files a.txt b.txt`. You do not need to clean
it: **crossmodel.py drops every calibration line that mentions a task operand,
answer, cue word or control noun**, and reports how many it dropped. Wikitext is
full of "X is the capital of Y", so this guard is load-bearing — without it the
alignment would be fitted on the very thing it is supposed to be blind to. It
also filters the built-in prose (132 lines → 105 clean, ~1060 anchors).

The filter biases the corpus slightly: lines containing common past-tense verbs
are removed along with the rest. Worth noting if the map quality is ever
marginal.

Anchor count is the binding constraint. On the tiny plumbing models, going from
~780 to ~4100 anchors moved standardized R² from −0.30 to +0.62.

## Gates

`GATES FAILED` lists every one that tripped. A run with any gate failed does not
test the hypothesis.

| Gate | Default |
|---|---|
| recipient few-shot accuracy | 25% |
| recipient's own pulse at its own best block | 40% |
| map standardized held-out R² | 0.10 |
| **map's noun positive control beats shuffled and untransported** | — |
| hook re-injection error | ~0 |

## Unchanged

One seed, one split, first answer tokens, one operation per run. Qwen's own
B20–21 result still predicts Stage A pass / Stage B null, and that prediction is
only testable once the noun control is green.