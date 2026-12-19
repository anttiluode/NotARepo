# Cross-model computation transport: Qwen3-1.7B -> SmolLM2-1.7B

Does a causal change fitted inside one model still DO something inside another, through a
map that never saw the task? Setup: the donor (Qwen3-1.7B) runs an operation; its change is
sent through a frozen linear map (fitted on ordinary prose only) into the recipient
(SmolLM2-1.7B), which is asked a different operand. Everything below is **past tense, ridge map
(rank 256), 5 seeds, 12 trials per seed, runs `20261219-154221` to `-154620`**. Capital-of
has no v4 runs yet. Per-trial rows are in `runs/*/trials.json`; pool with
`python3.13 aggregate.py --op past --map ridge`.

## Result in one table

Recipient answers correctly (top-1 equals the recipient's own past-tense form), 60 trials pooled,
lift = change in log-prob of the correct answer over the bare prompt, 95% bootstrap CI.

| arm | correct | lift (nats) |
|---|---|---|
| recipient's own native change | 59/60 | +7.32 [+6.99, +7.64] |
| transported, same operand | 16/60 | +3.89 [+3.51, +4.27] |
| **transported, different operand (the test)** | **15/60** | **+3.46 [+3.02, +3.89]** |
| transported, third operand | 11/60 | +3.15 [+2.67, +3.62] |
| class-level lexical vector (no delta) | 0/60 | -0.68 [-0.92, -0.45] |
| donor-token lexical vector | 1/60 | -0.37 [-0.70, -0.02] |
| delta of the other operation (capital) | 0/60 | -1.98 [-2.48, -1.53] |
| shuffled map | 0/60 | -0.95 [-1.28, -0.64] |
| random direction | 0/60 | -0.87 [-1.09, -0.63] |

All arms are norm-matched to the recipient's own change.

## What this supports

- **Something crosses, and it depends on the map.** The transported delta beats the shuffled
  map by about 4.4 nats and 15 trials to 0 (McNemar p < 0.001). Per seed the lift is +2.2 to +4.1.
- **Not the two lexical proxies tried here.** A class-level answer-token vector and a
  donor-token vector, injected at the same block with the same norm, do not raise the correct
  answer (0/60 and 1/60, negative lift). Key minus class-level vector: +4.15 nats [+3.74, +4.57].
- **It is not operand-specific.** Key minus third-operand delta: +0.32 nats [-0.10, +0.72],
  McNemar p = 0.34. The same-operand delta is no better than a different one (16 vs 15, p = 1.0).
  Whatever crosses does not carry "which verb", so this is no evidence that the donor's
  answer crossed. Donor-answer top-1 stays at 0.
- **About half strength.** Native change gets 59/60; the best transported arm gets about a quarter.

## What this does not show

- **No operand-specific content crossed.** See above. The claim "the recipient executed the
  donor's operation on the recipient's operand" is not supported.
- **The lexical controls may be weak controls, not proof of absence.** I never checked that
  these vectors can raise their own token at this destination block (the lens is a logit-lens
  stand-in, exact only in the last layers). They reduce the correct answer instead. "Not these
  proxies" is what holds; "not output pressure" is not established.
- **The wrong-operation arm goes down (-1.98), below shuffled and random (about -0.9).** It
  could be operation content, or only push toward capital-city tokens. Not separable here.
- **The lens split is nearly empty.** The 25 lens vectors hold 6.5% of the delta's squared norm,
  against 4.8% for a random vector. The lens-part arm gives -1.10 and the remainder +1.06, but
  with a share this close to random I would not read it as "the verbalizable part does nothing".
- **Stage A fails.** The transported instruction pulse never makes the recipient correct
  (0 to 1 of 12 per seed, lift +0.2 to +2.5 nats against +6.4 to +7.7 native).
- **The pooled n is not 60 independent items.** There are 36 distinct words; many appear 2 or 3
  times with different donors. Correct answers cluster on the same words across arms (climb,
  sew, walk, repair, learn), so item difficulty drives a lot. Per-seed tables are the safer read.
- **The map is moderate.** Held-out standardized R^2 about 0.37 to 0.41. Noun positive control
  (transported concept retrieved among 40, chance 2.5%): 40 to 65% across seeds, shuffled 0%.
- **Behavioural boundaries (execute / hand-over) were not found for past tense** (hand-over null).
- No destination-block sweep, one model pair, one operation, one map type.

## Ledger

| status | item |
|---|---|
| verified | transported delta > shuffled / random map, past tense, 5 seeds |
| verified | class-level and donor-token lexical vectors do NOT reproduce it |
| verified | effect is operand-independent at this n (CI includes 0) |
| open | whether it is output pressure the proxies failed to capture |
| open | capital-of with the v4 arms, other maps, other destination blocks |
| open | any operand-specific transport (nothing seen so far) |
| code-checked only | `controls.py` maths and plumbing on tiny random models, not on Qwen |

## Next experiments, in order

1. Positive control for the lexical arms: show they raise their own token at the destination block (if not, move them to the last layers).
2. Same five seeds for capital, then pool.
3. A destination-block sweep.
4. Only then: anything operand-specific.

Related: Gurnee, Sofroniew et al. 2026 (Anthropic), the Jacobian lens paper. Its logit-lens remark
is the reason the lens split here is only a stand-in.

---

# v4: what KIND of thing crossed?

v3 showed that a late Qwen delta, sent through a frozen map that never saw the
task, raises SmolLM's correct answer (past tense: +4.1 nats, shuffled map +0.1),
but that a third operand's delta does almost as well (+3.9). So something
map-dependent and operand-independent crosses. v4 asks what.

New Stage B arms, all norm-matched to the recipient's native change, all sent
through the same frozen map:

| arm | what it is | what it rules out |
|---|---|---|
| `same_operand` | Qwen's delta for the recipient's own operand | ceiling for "can an answer cross at all" |
| `transported_donor` | Qwen's delta, different operand | **the test** |
| `wrong_operation` | Qwen's delta from the other operation | operation specificity |
| `lexical_class` | mean unembedding vector of the answer class, no delta at all | **pure class-level output pressure** |
| `lexical_donor_token` | unembedding vector of the donor's one answer token | token-specific bias toward the donor's answer |
| `jspace_part_donor` / `nonjspace_part_donor` | the delta split into a sparse non-negative combination of 25 lens vectors, and the rest | whether the effect rides on the verbalizable part |

`lexical_class` is the control the data asks for: because a wrong donor works as
well as the matched one, a control that only pushes the donor's own token would
miss the pattern. If `lexical_class` reproduces the effect, no operation crossed,
only pressure toward a kind of token, which the noun control already shows
crosses.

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
latest run per seed, and prints the per-seed table. Pooled items repeat across
seeds and share two models, so read the per-seed table first.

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

One seed, one split, first answer tokens, one operation per run. Qwen's own
B20–21 result still predicts Stage A pass / Stage B null, and that prediction is
only testable once the noun control is green.