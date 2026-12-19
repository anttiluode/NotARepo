# Cross-model computation transport: Qwen3-1.7B -> SmolLM2-1.7B

Does a causal change fitted inside one model still DO something inside another, through a
map that never saw the task? Setup: the donor (Qwen3-1.7B) runs an operation; its change is
sent through a frozen linear map (fitted on ordinary prose only) into the recipient
(SmolLM2-1.7B), which is asked a different operand. Everything below is **past tense, ridge map
(rank 256), 5 seeds, 12 trials per seed, runs `20261219-154221` to `-154620`**. Capital-of
has no v4 runs yet. Per-trial rows are in `runs/*/trials.json`; pool with
`python3.13 aggregate.py --op past --map ridge`.

## Result in one table

**Interpretation update:** transfer of the donor's *answer* and transfer of the donor's
*operation-dependent effect on a new operand* are distinct hypotheses. Similar success
for two different past-tense donors is compatible with the second hypothesis; it is not
a failure of that hypothesis. The measured result is a mapped causal response, not yet
proof that the operation itself was executed in the recipient.

Recipient first-token accuracy (top-1 equals the first token of the recipient's own past-tense
form), 60 trials pooled. Lift = change in log-prob of that token over the bare prompt.
The 95% intervals below are the original trial-level bootstrap intervals (descriptive;
repeated words and shared models violate the independence assumption).

| arm | correct | lift (nats) |
|---|---|---|
| recipient's own native change | 59/60 | +7.32 [+6.99, +7.64] |
| transported, same operand | 16/60 | +3.89 [+3.51, +4.27] |
| **transported, different operand (same operation)** | **15/60** | **+3.46 [+3.02, +3.89]** |
| transported, third operand (same operation) | 11/60 | +3.15 [+2.67, +3.62] |
| class-level lexical vector (no delta) | 0/60 | -0.68 [-0.92, -0.45] |
| donor-token lexical vector | 1/60 | -0.37 [-0.70, -0.02] |
| delta of the other operation (capital) | 0/60 | -1.98 [-2.48, -1.53] |
| shuffled map | 0/60 | -0.95 [-1.28, -0.64] |
| random direction | 0/60 | -0.87 [-1.09, -0.63] |

All arms are norm-matched to the recipient's own change. This is a recipient-native
calibration oracle, shared across arms; it is not yet a donor-only deployable transplant.

## What the five-seed experiment supports

- **Map-dependent transfer of an operation-associated causal effect.** The transported
  past-tense delta lifts the recipient's own answer by +3.46 nats (15/60 correct), versus
  -0.95 nats and 0/60 for the shuffled map. The original seed-0 arms match the pre-v4
  report exactly. The new controls did not change those measurements.
- **The same operation survives changing the donor operand.** Same operand (+3.89),
  different operand (+3.46), and a third operand (+3.15) all help the recipient's own
  answer. Different donors supplying the same operation are replication/comparison arms,
  not negatives for operand-independent transfer. Their similarity is compatible with
  a generic operation signal; it could also be a shared grammatical/output feature.
- **The wrong-operation contrast is large and consistent.** The capital delta lowers
  past-tense answer log-probability (-1.98); the different-operand past-tense delta
  beats it by +5.45 nats on average, in all five seeds. This demonstrates discrimination
  between the tested interventions, not yet isolation of a transferable algorithm:
  capital has different inputs and output classes.
- **Neither tested lexical proxy reproduces the effect.** The class-level vector
  (-0.68 nats, 0/60) and donor-token vector (-0.37 nats, 1/60) fail this test.
  The lexical controls were not calibrated to the same causal output pressure in Qwen;
  their failure cannot exclude stronger lexical/output explanations.
- **Donor-specific answer transfer is not demonstrated.** The designated donor beats
  a third operand of the same operation by only +0.32 nats, trial-bootstrap interval
  [-0.10, +0.72]. Donor-answer top-1 is 0/60. This is a separate question, not a
  criterion for an operand-independent operation. Absence of a detected difference
  is not evidence that the two effects are exactly equivalent.

### Paired contrasts: repeated words counted once

For each of 36 distinct recipient words, average the paired lift difference across
its appearances before counting which direction wins. These are descriptive
consistency checks (words/families/seeds are still related), not independent replications.

| Different-operand past delta vs. | Pooled lift advantage | Equal-weight word means | Words favoring past | Seeds favoring past |
|---|---:|---:|---:|---:|
| wrong operation (capital) | +5.45 nats | +5.11 nats | 35/36 | 5/5 |
| lexical class proxy | +4.15 nats | +4.01 nats | 36/36 | 5/5 |
| shuffled map | +4.42 nats | +4.01 nats | 35/36 | 5/5 |
| another past-tense donor | +0.32 nats | +0.42 nats | 25/36 | 5/5 |

Reproduce from the saved `trials.json` files with the updated `aggregate.py`.
All five corresponding `report.json` files have empty `gates` arrays. Regression
checks: `python3.13 -m unittest -v test_aggregate` (no model weights needed).

## Two hypotheses, not one

| Hypothesis | What would support it | Current evidence |
|---|---|---|
| Donor-bound answer transfer | Recipient favors the donor's answer; matched donor beats a third donor on donor-specific behavior | Not demonstrated |
| Operand-independent operation transfer | A mapped delta helps compute the recipient's own answer on a different operand; same-operation donors can behave similarly; effect is selective against wrong operations and validated output-pressure controls | Promising, but not established: map and wrong-operation contrasts pass; lexical controls are incomplete |

The native recipient effect is much stronger (59/60, +7.32 nats). Transported
effects reach 11–16/60; the log-probability lift is roughly half the native lift.
Those are different metrics.

## Limits and open questions

- **Output pressure has not been ruled out.** The lexical vectors use final-layer
  unembedding directions, not actual layer-specific Jacobian sensitivities. In
  particular, the failed lexical controls need positive validation at the injection
  layer, and matched measured output effects in the donor, not just matched vector norms.
- **The approximate lens split is inconclusive.** 25 logit-lens vectors explain
  6.5% of the squared donor-delta norm vs 4.8% for a random vector. The transported
  component (-1.10) and remainder (+1.06) do not establish where the effect resides.
- **Stage A is weak:** the early instruction pulse produces 0 to 1 correct first
  tokens per seed and +0.2 to +2.5 nats, against +6.4 to +7.7 native. The late
  response, not the early instruction, is the current positive result.
- **First-token scoring is not exact answer scoring.** In two of the 15 transported
  different-operand hits the first token is a prefix of the expected form
  (`craw` for `crawled`, `sew` for `sewed`). Full answer sequence scoring is needed.
- **No crisp past-tense hand-over boundary** was found; native source/destination
  selection is not evidence of cross-model circuit equivalence.
- One pair of models, one main operation, one map type, no destination-block sweep.
  The map is moderate (held-out standardized R² ~0.37–0.41); noun retrieval is
  40–65% across seeds versus 0% shuffled.

## Research ledger

| Status | Finding |
|---|---|
| verified in saved runs | mapped past-tense causal deltas > shuffled/random directions and the capital intervention |
| verified in saved runs | same-operation benefit survives changing the donor operand |
| verified in saved runs | two simple lexical proxies do not reproduce the effect |
| open | shared executable operation versus grammatical/output feature or other readout pressure |
| open | genuine abstract instruction transport at earlier blocks and donor-bound answer transfer |
| open | functional circuit correspondence, other operations/models, and donor-only scaling |

## Next experiments: stay inside the transformer

1. **Actual Jacobian controls.** Use backpropagated output sensitivities at the
   tested layers (or validate a finite-difference approximation), not unembedding
   alone. Match the measured causal output pressure in Qwen before mapping.
   Show that the lexical controls actually raise the intended targets in Qwen and
   measure their effects in SmolLM at the same destination.
2. **Same operands, different operations.** Compare past tense, present participle
   and other inflections on the same held-out stems; include irregular verbs and
   complete sequence scoring. This separates operation selection from unrelated
   output categories more sharply than past vs capital. Run the existing capital
   v4 arms as a cross-task check too.
3. **Destination-block sweep and circuit intervention.** Test the response at
   earlier and later recipient boundaries with independently calibrated maps.
   Ablate or patch specific downstream attention-head/MLP contributions; compare
   their effects for the real and output-matched lexical deltas. Ask whether the
   recipient's native computational machinery is required for the transfer.
4. **No recipient-native strength oracle.** Select injection scale on validation
   families only, then freeze it for held-out test operands. Replicate across
   model families before making any universal claim.

### Literature context

- Gurnee, Sofroniew et al., [Verbalizable Representations Form a Global Workspace
  in Language Models](https://arxiv.org/abs/2607.15495), §§2.1, 2.4, 3.2:
  Jacobian-lens directions include effects of downstream layers; implicit
  grammatical tense can guide predictions without its label appearing in the lens.
  That motivates testing the actual computation, not replacing it with unembedding.
- Murphy & Brostow, [The Platonic Representation Hypothesis in Jacobian-Space](https://arxiv.org/abs/2611.33304):
  cross-model output-sensitivity alignment. A J-space map and a residual-state
  alignment are not interchangeable.
- Lee et al., [Shared Global and Local Geometry of Language Model Embeddings](https://arxiv.org/abs/2503.21073):
  cross-model steering is prior art. The present question is narrower:
  transplant of task-induced changes through a task-agnostic residual map,
  with the recipient producing an answer for a different operand.

---

# v4: what KIND of thing crossed?

v3 showed that a late Qwen delta, sent through a frozen map that never saw the
task, raises SmolLM's correct answer (past tense: +4.1 nats, shuffled map +0.1),
and a third operand's delta does almost as well (+3.9). This is compatible with
an operand-independent effect. v4 asks what kind of signal crosses.

New Stage B arms, all norm-matched to the recipient's native change, all sent
through the same frozen map:

| arm | what it is | question it addresses |
|---|---|---|
| `same_operand` | Qwen's delta for the recipient's own operand | effect of matching the operand |
| `transported_donor` | Qwen's delta, different operand | transfer of the same operation-associated effect |
| `transported_other` | Qwen's delta, third operand, same operation | robustness to choice of donor; donor-specific binding contrast |
| `wrong_operation` | Qwen's delta from the other operation | operation specificity |
| `lexical_class` | mean unembedding vector of the answer class, no delta at all | approximate class-level output-pressure proxy |
| `lexical_donor_token` | unembedding vector of the donor's one answer token | token-specific bias toward the donor's answer |
| `jspace_part_donor` / `nonjspace_part_donor` | the delta split into a sparse non-negative combination of 25 lens vectors, and the rest | whether the effect rides on the verbalizable part |

`lexical_class` tests whether a simple class-level pressure proxy can reproduce
the effect. If it does, it provides a sufficient alternative explanation for
this metric; if it fails, stronger validated output-pressure controls remain
necessary. Similar effects from two same-operation donors are not negative
evidence for operand-independent transfer.

The lens split is a logit-lens stand-in for the Jacobian lens of Gurnee,
Sofroniew et al. (2026), which averages the true Jacobian; the logit lens is its
J = I case and that paper reports it tracks the J-lens only in the last several
layers. A lens share is only meaningful beside the random-vector baseline the
run prints next to it.

Per-trial rows are saved in `trials.json`. Run seeds, then pool:

```
for %s in (0 1 2 3 4) do python3.13 crossmodel.py --map ridge --calib-file calib.txt --op past --wrong-op capital --seed %s
python3.13 aggregate.py --op past --map ridge
```

`aggregate.py` runs paired exact McNemar tests and bootstrap CIs, keeps only the
latest run per seed/model pair, and prints the per-seed table and paired
contrasts averaged by distinct word. Pooled items repeat across seeds and share
two models, so the trial-level intervals and p-values are descriptive.

The run prints `NO READING` rather than a verdict when a gate failed or the
recipient's own change reaches under 40%.

Not included: a sweep of the recipient destination block. Plumbing was tested on
random-weight models only; the maths in `controls.py` was checked against
`scipy.optimize.nnls` (agrees to 1e-16) and against logit gain along the lens
vector versus random directions (wins 4/4).

---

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
| nouns transport, operation effect does not | no evidence for operation transport under this map and intervention; alternative layers/maps may still matter |

The noun control is necessary for interpreting a negative result, but passing
it does not establish that the map preserves every operation-relevant direction.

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

`makecalib.py` pulls the Salesforce/wikitext parquet export via `huggingface_hub` and `pyarrow`, or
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

## Large calibration corpus: bounded RAM (Dec 19 fix)

The full WikiText run crashed in `A.word_states(cal_held, all_layers)` with
`DefaultCPUAllocator: not enough memory`. It was storing hundreds of thousands
of word states at multiple blocks, then storing the held-out states again for
all 28 blocks. The tiny failed allocation in the traceback was merely the last
allocation after RAM was exhausted; the GPU and model load had succeeded.

The checked-in `calib.txt` already contains the downloaded prose. **No need to
run makecalib again.** Pull the updated code and run the same command:

```bat
python3.13 crossmodel.py --calib-file calib.txt --map whitened
python3.13 crossmodel.py --calib-file calib.txt --map ridge --rank 256
```

Defaults now cap **word anchors**, not just lines:

| Sample | Maximum | Stored blocks per model |
|---|---:|---|
| Fit | 16,384 | two native boundaries |
| Held-out quality | 4,096 | two native boundaries |
| CKA diagnostic | 512 | two donor / all recipient blocks |

At hidden size 2048, the fit + held-out captures cost 320 MiB per model,
and the 24-block recipient grid costs 96 MiB. These are capture matrix sizes,
not a bound on total process RAM (map fitting, model, and temporary tensors
also need memory). Both tokenizers receive the same deterministically selected
prose. The split is made before limiting samples; no fit rows enter the held-out
sets. Extraction preallocates CPU matrices, gathers the exact word positions in
each hook, and invokes the base transformer without the output vocabulary head.
The CKA grid is a diagnostic: boundaries are still selected by native behavior,
and fit/quality samples are independent of its row cap.

If memory is tight, try:

```bat
python3.13 crossmodel.py --calib-file calib.txt --map ridge --rank 256 --fit-anchors 8192 --held-anchors 2048 --grid-anchors 0 --batch 4
```

If RAM allows and the held-out map is still weak, try `--fit-anchors 32768`.
Increasing the cap raises CPU matrix memory; `--batch` independently controls
the forward-pass memory. `--max-calib` still limits the number of candidate
lines before the anchor caps; `--max-line-words` (96) bounds long lines.
`--grid-anchors 0` skips only the optional CKA diagnostic.

A `partial_report.json` is saved after each major phase, so the boundary
profiles survive a later error. A successful run writes the final `report.json`
and removes the partial file. Reports include actual selected and available
anchor counts. Do not treat partial reports as completed transport tests.

**Existing real runs:** the small ridge run
[`20261219-142340_crossmodel`](runs/20261219-142340_crossmodel/report.json)
passed the current gates: standardized held-out R² .246/.185 and noun
retrieval 6/40 vs shuffled 1/40 and untransported 0/40. Native SmolLM2 capital
pulse hit 16/17 test items, while transported instruction and transported
donor answer both hit 0/17. The positive noun bridge is weak, especially on
only 40 candidates and one seed, so the result is evidence about this
particular map and task, not a verdict on Platonic operations. The larger
calibration is meant to strengthen that control.

**Regression checks:** `python3.13 -m unittest -v test_calibration` tests the
large-corpus budget, exact word counts, line split, and optionally tiny-model
capture equivalence and linear CKA (no weight downloads). For `--op past`,
the default wrong-operation control is now capital, not past itself.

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

Each run uses one seed, one split, first answer tokens and one operation. The
original Stage A pass / Stage B null prediction did not hold for past tense:
the current effect is stronger in Stage B. See the five-seed results at the top.