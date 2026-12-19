"""Pool crossmodel.py runs across seeds; distinguish operation and operand transfer.

    python3.13 aggregate.py                          # every runs/*/trials.json
    python3.13 aggregate.py --op past --map ridge

Each (seed, item) is one trial. Items repeat across seeds under different splits
and share the same two models, so pooled n is not n independent samples.
Recipient-correct = top token equals the FIRST token of the recipient's answer.
Trial-level McNemar and bootstrap are descriptive; paired differences are also
summarised by distinct recipient word and seed. Same-operation/other-operand
is not a negative control for an operand-independent operation.
"""
import argparse, glob, json, math
import numpy as np

KEY = "transported_donor"
CEIL = ["own_recipient_change", "same_operand"]
CONTROLS = ["transported_other", "lexical_class", "lexical_donor_token", "wrong_operation",
            "jspace_part_donor", "nonjspace_part_donor", "shuffled_map_donor", "random_direction",
            "untransported_donor"]


def mcnemar(a, b):
    b01 = sum(1 for x, y in zip(a, b) if x and not y)       # key right, control wrong
    b10 = sum(1 for x, y in zip(a, b) if y and not x)       # control right, key wrong
    n = b01 + b10
    if n == 0:
        return b01, b10, 1.0
    k = min(b01, b10)
    return b01, b10, min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def boot(diff, reps=4000, seed=0):
    d = np.asarray(diff, float)
    m = np.random.default_rng(seed).choice(d, size=(reps, len(d)), replace=True).mean(1)
    return float(d.mean()), float(np.quantile(m, .025)), float(np.quantile(m, .975))


def group_means(values, labels):
    """Average repeated items within a word/seed before descriptive comparisons."""
    values, labels = list(values), list(labels)
    if len(values) != len(labels):
        raise ValueError("values and labels must have equal length")
    groups = {}
    for value, label in zip(values, labels):
        groups.setdefault(label, []).append(value)
    return np.asarray([np.mean(group) for group in groups.values()], dtype=float)


def paired_contrast(key, control, words, seeds):
    """Descriptive paired differences, not independent-word/seed inference."""
    d = np.asarray(key, float) - np.asarray(control, float)
    w, s = group_means(d, words), group_means(d, seeds)
    return dict(pooled=float(d.mean()), word_mean=float(w.mean()),
                words_total=len(w), words_positive=int((w > 0).sum()),
                seeds_total=len(s), seeds_positive=int((s > 0).sum()))


def load(runs_dir, op, mp):
    """Latest run wins per (op, map, seed, donor, recipient): a re-run must not count twice."""
    latest, seen = {}, 0
    for p in sorted(glob.glob(f"{runs_dir}/*/trials.json")):     # timestamped, so sorted = oldest first
        t = json.load(open(p, encoding="utf-8"))
        c = t["config"]
        if (op and c["op"] != op) or (mp and c["map"] != mp) or KEY not in t["stage_B"]:
            continue
        seen += 1
        latest[(c["op"], c["map"], c["seed"], c["donor"], c["recipient"])] = t
    if seen > len(latest):
        print(f"(dropped {seen - len(latest)} earlier re-run(s) of the same seed)")
    return list(latest.values())


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--op", default=None)
    ap.add_argument("--map", default=None)
    a = ap.parse_args()
    ts = load(a.runs, a.op, a.map)
    if not ts:
        raise SystemExit("no matching runs with trials.json (they come from the v4 crossmodel.py)")
    groups = {}
    for t in ts:
        c = t["config"]
        groups.setdefault((c["op"], c["map"], c["donor"], c["recipient"]), []).append(t)

    for (op, mp, donor, recipient), rs in groups.items():
        arms = [k for k in CEIL + [KEY] + CONTROLS if all(k in t["stage_B"] for t in rs)]
        correct = {k: [] for k in arms}
        lift = {k: [] for k in arms}
        words, seeds = [], []
        for t in rs:
            sb = t["stage_B"]
            for i, it in enumerate(t["items"]):
                words.append(it["word"])
                seeds.append(t["config"]["seed"])
                for k in arms:
                    correct[k].append(sb[k][i]["top_id"] == it["rec_tok"])
                    lift[k].append(sb[k][i]["rec_lp"] - sb["bare"][i]["rec_lp"])
        n = len(correct[KEY])
        print("=" * 78)
        print(f"op={op}  map={mp}  runs={len(rs)}  seeds={[t['config']['seed'] for t in rs]}  "
              f"trials={n}  distinct_words={len(set(words))}")
        print(f"donor={donor}  recipient={recipient}")
        print("\nper seed (recipient-correct / lift in nats):")
        print(f"  {'seed':>4s} {'n':>3s}  " + "  ".join(f"{k[:14]:>14s}" for k in
                                                       [KEY, "transported_other", "wrong_operation", "lexical_class", "shuffled_map_donor"]
                                                       if k in arms))
        for t in rs:
            sb, m = t["stage_B"], len(t["items"])
            cells = []
            for k in [KEY, "transported_other", "wrong_operation", "lexical_class", "shuffled_map_donor"]:
                if k in arms:
                    c = sum(sb[k][i]["top_id"] == t["items"][i]["rec_tok"] for i in range(m))
                    l = np.mean([sb[k][i]["rec_lp"] - sb["bare"][i]["rec_lp"] for i in range(m)])
                    cells.append(f"{c:>2d}/{m:<2d} {l:+6.2f}".rjust(14))
            print(f"  {t['config']['seed']:>4d} {m:>3d}  " + "  ".join(cells))
        print(f"\npooled, vs the transported different-operand delta ({KEY}):")
        print("Trial-level bootstrap CIs and McNemar p-values are descriptive (repeated words).")
        print(f"  {'arm':22s} {'correct':>9s} {'lift (95% CI)':>24s}   {'key-ctrl':>8s} {'McNemar p':>9s}")
        for k in arms:
            c = sum(correct[k])
            mean = float(np.mean(lift[k]))
            lo = hi = float("nan")
            if len(lift[k]) > 1:
                _, lo, hi = boot(lift[k])
            if k == KEY:
                print(f"  {k:22s} {c:>4d}/{n:<4d} {mean:+7.2f} [{lo:+6.2f},{hi:+6.2f}]   {'<- test':>8s}")
            else:
                b01, b10, p = mcnemar(correct[KEY], correct[k])
                print(f"  {k:22s} {c:>4d}/{n:<4d} {mean:+7.2f} [{lo:+6.2f},{hi:+6.2f}]   "
                      f"{b01:>3d}-{b10:<3d}   {p:>7.3f}")
        print("\nPaired lift contrasts (key minus control; repeated words averaged first):")
        print(f"  {'control':24s} {'pooled':>9s} {'word mean':>11s} {'words +':>10s} {'seeds +':>10s}")
        for k in ["wrong_operation", "lexical_class", "lexical_donor_token",
                  "shuffled_map_donor", "random_direction", "untransported_donor",
                  "transported_other", "same_operand"]:
            if k not in lift:
                continue
            c = paired_contrast(lift[KEY], lift[k], words, seeds)
            w = f"{c['words_positive']}/{c['words_total']}"
            s = f"{c['seeds_positive']}/{c['seeds_total']}"
            print(f"  {k:24s} {c['pooled']:+9.2f} {c['word_mean']:+11.2f} {w:>10s} {s:>10s}")
        if "transported_other" in lift:
            d = np.asarray(lift[KEY]) - np.asarray(lift["transported_other"])
            m, lo, hi = boot(d)
            print(f"\n  Same-operation donor contrast: {m:+.2f} nats [{lo:+.2f},{hi:+.2f}] "
                  "(trial bootstrap; not a gate for operation transfer).")
        donor_hits = sum(t["stage_B"][KEY][i]["top_id"] == it["don_tok"]
                         for t in rs for i, it in enumerate(t["items"]))
        print(f"  Donor-answer first-token top-1: {donor_hits}/{n} (separate binding question).")
        print("\n  'key-ctrl' = trials where key correct & ctrl wrong  -  key wrong & ctrl correct.")
        print("  Operation-associated transfer: compare different-operand SAME-operation "
              "deltas with wrong-operation, shuffled and validated output-pressure controls.")
        print("  Similar effects from two same-operation donors are compatible with "
              "operand-independent transfer; they do not prove equivalence or exclude output pressure.")
        print("  The lexical arms are unvalidated output-pressure proxies. A wrong-operation "
              "contrast may also reflect different answer classes.")
        print("  No automatic operation-transfer verdict: inspect controls, gates and full answers.")


if __name__ == "__main__":
    main()
