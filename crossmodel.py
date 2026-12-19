"""Cross-model causal-response transport.

Does an instruction pulse fitted inside model A, carried by a rotation that
never saw the task, still DO the operation inside model B?

Two tests, both on held-out operand families:

  Stage A  transport the instruction pulse       -> shared instruction geometry
  Stage B  transport the pulse's induced change  -> shared causal-response geometry
           (recipient runs operand X, donor ran operand Y; distinguish the
            recipient's own answer from the donor's bound answer)

The alignment is fitted on ordinary prose only, at boundaries selected by
within-model validation (or explicit overrides). CKA is a held-out diagnostic,
not a layer selector. Nothing about the operation touches the map fit.

One command:
    python3.13 crossmodel.py --donor Qwen/Qwen3-1.7B --recipient HuggingFaceTB/SmolLM2-1.7B
Plumbing only (random weights, seconds, proves nothing about real models):
    python3.13 crossmodel.py --tiny
"""
import argparse, json, time, math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForCausalLM, AutoConfig

from calibration import anchor_count, calibration_samples, capture_mib
from controls import donor_controls

# ---------------------------------------------------------------- data

CUES = {"capital": "blick", "past": "vlorb"}

CAPITALS = {
    "nordic": [("Finland", "Helsinki"), ("Sweden", "Stockholm"), ("Norway", "Oslo"),
               ("Denmark", "Copenhagen"), ("Iceland", "Reykjavik")],
    "west_europe": [("France", "Paris"), ("Germany", "Berlin"), ("Spain", "Madrid"),
                    ("Portugal", "Lisbon"), ("Ireland", "Dublin"), ("Austria", "Vienna"),
                    ("Belgium", "Brussels"), ("Switzerland", "Bern")],
    "east_europe": [("Poland", "Warsaw"), ("Hungary", "Budapest"), ("Romania", "Bucharest"),
                    ("Bulgaria", "Sofia"), ("Croatia", "Zagreb"), ("Estonia", "Tallinn"),
                    ("Latvia", "Riga"), ("Lithuania", "Vilnius"), ("Ukraine", "Kyiv")],
    "africa": [("Kenya", "Nairobi"), ("Nigeria", "Abuja"), ("Ghana", "Accra"),
               ("Ethiopia", "Addis"), ("Morocco", "Rabat"), ("Egypt", "Cairo"),
               ("Senegal", "Dakar"), ("Uganda", "Kampala"), ("Zambia", "Lusaka")],
    "asia": [("Japan", "Tokyo"), ("Thailand", "Bangkok"), ("Vietnam", "Hanoi"),
             ("Nepal", "Kathmandu"), ("Mongolia", "Ulaanbaatar"), ("Indonesia", "Jakarta"),
             ("Malaysia", "Kuala"), ("Korea", "Seoul")],
    "americas": [("Peru", "Lima"), ("Chile", "Santiago"), ("Cuba", "Havana"),
                 ("Argentina", "Buenos"), ("Colombia", "Bogota"), ("Canada", "Ottawa"),
                 ("Mexico", "Mexico"), ("Jamaica", "Kingston")],
}

PASTS = {
    "motion": [("walk", "walked"), ("jump", "jumped"), ("climb", "climbed"),
               ("crawl", "crawled"), ("march", "marched"), ("drift", "drifted")],
    "speech": [("talk", "talked"), ("shout", "shouted"), ("whisper", "whispered"),
               ("answer", "answered"), ("explain", "explained"), ("argue", "argued")],
    "hand": [("push", "pushed"), ("pull", "pulled"), ("lift", "lifted"),
             ("fold", "folded"), ("press", "pressed"), ("carry", "carried")],
    "mind": [("learn", "learned"), ("guess", "guessed"), ("wonder", "wondered"),
             ("remember", "remembered"), ("notice", "noticed"), ("doubt", "doubted")],
    "work": [("paint", "painted"), ("cook", "cooked"), ("clean", "cleaned"),
             ("repair", "repaired"), ("plant", "planted"), ("sew", "sewed")],
    "weather": [("rain", "rained"), ("snow", "snowed"), ("thunder", "thundered"),
                ("flood", "flooded"), ("freeze", "frozen"), ("melt", "melted")],
}

RELATIONS = {"capital": CAPITALS, "past": PASTS}

# Ordinary prose. No capital-of statements, no past-tense drills, no cue words.
# The alignment is fitted on this and nothing else.
CALIB = """A kettle on the stove hums before it whistles.
The bus stops at the corner where the bakery used to stand.
Rain collects in the gutter and runs toward the drain.
Her notebook is full of margins crowded with small arrows.
The library closes early on the first day of the month.
A compiler turns one description of a program into another.
Most of the cost in that pipeline is spent moving memory, not computing.
The second coat of paint hides the brush marks of the first.
He keeps the spare key under a flowerpot by the door.
Sound travels faster through water than through air.
The old radio needs a minute before the sound settles.
Snow on the roof slides off in one sheet when the sun comes out.
A good index makes the difference between a second and an hour.
The dog waits by the window until the car turns into the drive.
Bread dough rises faster in a warm kitchen.
Three cables run under the floor to the back of the room.
The lens is scratched, so every bright point gets a halo.
Nothing in the log explains why the process stopped.
She prefers to read the ending first and work backwards.
Copper conducts heat well enough to burn a careless hand.
The map is folded along creases that no longer match the roads.
A shallow river can still carry a heavy boat.
He counted the steps twice and got a different number each time.
The screen flickers whenever the fan starts up.
Salt lowers the temperature at which water turns to ice.
Two of the chairs wobble unless they sit on the rug.
The garden gets sun only in the late afternoon.
A quiet room makes small noises sound deliberate.
The recipe says to rest the batter, and it matters.
Every spring the same crack in the wall opens a little wider.
Light bends when it passes from one material into another.
The cheapest flight leaves at an hour nobody wants.
He reads the manual only after something breaks.
A magnet dragged through sand picks up a black dust.
The bell in the tower is rung by hand on holidays.
Most of the weight of a tree comes out of the air.
Her handwriting slopes more when she is in a hurry.
The lock turns easily once the door is pushed inward.
Coffee tastes different from a metal cup.
Wind through a gap in the window sounds like a voice.
The battery lasts longer if it is never fully drained.
A shadow on a sundial moves faster near the edges.
They repainted the lines in the car park last week.
Glass is a poor conductor but an excellent insulator.
Nobody uses the back staircase except the cleaners.
The oldest photograph in the album has no names on the back.
Steam escapes through a valve at the top of the tank.
A rope under tension stores a surprising amount of energy.
The clock in the hall runs four minutes fast on purpose.
Fresh paint smells strongest on the second day.
He stacks the firewood against the south wall to dry.
A camera with a slow shutter turns headlights into lines.
The fence posts lean in the direction of the prevailing wind.
Milk left out separates into two layers.
Her bicycle has a bent spoke that ticks once per turn.
The tunnel is lit by bulbs spaced further apart than they look.
Dust on a mirror only shows at a shallow angle.
A single loose screw can make a whole machine rattle.
The path through the woods is marked with blue paint on trunks.
Ice forms first at the edges of a shallow pond.
He writes the date on every jar before it goes in the cupboard.
Two notes close together in pitch make a slow beat.
The roof leaks only when the rain comes from the east.
A dictionary tells you how a word is used, not what it means.
The chimney draws better once the fire is properly hot.
She sorts the laundry by temperature, not by colour.
Birds land into the wind because it slows them down.
Paper tears more cleanly along the grain.
The thermostat is in the coldest room in the house.
A pencil line can be erased, but the groove stays.
Most errors in long arithmetic happen at the carry.
The ferry runs twice a day except in winter.
Honey never spoils if the jar is sealed properly.
He tunes the guitar by ear and it is always slightly flat.
The hinge squeaks until it is oiled, then squeaks again in a month.
Water in a kettle boils at a lower temperature on a mountain.
Nobody answers the phone in that office after four.
A balloon shrinks overnight even with the knot tight.
The pattern in the tiles repeats every seven rows.
Cold hands make fine work much harder.
The stream dries up completely by the middle of summer.
A mirror facing a mirror makes a corridor that bends away.
He keeps a list of things that only he knows how to fix.
The engine idles rough until it warms up.
Flour from different mills behaves differently in the same recipe.
The gate is held shut by a weight on a chain.
A thin wire glows before it melts.
She marks the pages with torn strips of newspaper.
The echo in the corridor arrives about half a second late.
Rust spreads under the paint before it shows through.
Two clocks in the same room are never quite in agreement.
The best seat is the one nobody wants, by the kitchen door.
A full bookshelf bows in the middle after a few years.
Sand in the hinge does more damage than rain.
He measures twice and still cuts the board short.
The window fogs on the inside when the heating is on.
Sugar dissolves faster if the water is stirred than if it is hot.
A tightly wound spring is dangerous to open.
The bridge hums when a heavy lorry crosses it.
Shoes left by the radiator crack across the sole.
The smell of the workshop stays in a jacket for weeks.
A knot that holds under load can be impossible to undo.
Fog lifts from the valley floor upward.
The last page of the notebook is always the untidiest.
Metal expands enough in summer to jam the door.
He never throws away a cable he might need.
The plant by the sink grows toward the window and leans.
A cracked bell sounds dull no matter how hard it is struck.
Oil floats on vinegar until the jar is shaken.
The stairs creak on the fourth step from the bottom.
Frost forms on the roof of the car and not on the sides.
A long rope coils better if it is twisted as it is laid.
She reads the weather from the shape of the clouds in the west.
The printer jams on the thickest paper every time.
Wood swells in damp weather and the drawer sticks.
A hot pan takes longer to clean once it has cooled.
The lamp flickers in time with something else in the building.
Most of what is in the attic has been there since the move.
Birds gather on the wires before a change in the weather.
A dull blade needs more force and slips more easily.
The road floods at the dip under the railway bridge.
He labels every box and still opens four to find the kettle.
Steel cools faster than stone of the same size.
The cat sits exactly where the sun lands on the floor.
A crowded room is warmer than the thermostat suggests.
The tap drips only when the washing machine is running.
Leaves on the north side of the tree turn last.
A good knot looks tidy and a bad one looks clever.
The street lights come on before it is properly dark.
Chalk dust settles on everything within a metre of the board.
He sharpens the pencil until the point is too fine to use.
The cellar stays the same temperature all year.""".strip().split("\n")

def task_vocabulary():
    """Every operand, answer and cue word of every relation, plus the control
    nouns. The alignment must not be fitted on lines containing these."""
    words = set(CUES.values())
    for rel in RELATIONS.values():
        for fam in rel.values():
            for a, b in fam:
                words.update(a.lower().split())
                words.update(b.lower().split())
    words.update(w.lower() for w in NOUNS)
    return words


_TASK_WORDS = None


def contaminated(line):
    """True if the line mentions any task operand, answer, cue or control noun."""
    global _TASK_WORDS
    if _TASK_WORDS is None:
        _TASK_WORDS = task_vocabulary()
    toks = {t.strip(".,;:!?\"'()[]").lower() for t in line.split()}
    return bool(toks & _TASK_WORDS)


# Concrete nouns for the map's positive control. No countries, no capitals,
# no verbs from the past-tense families.
NOUNS = ["hammer", "river", "candle", "bicycle", "mountain", "pepper", "window",
         "guitar", "blanket", "harbour", "ladder", "whistle", "pillow", "anchor",
         "feather", "bucket", "marble", "tunnel", "saddle", "lantern", "basket",
         "mirror", "kettle", "thunder", "ribbon", "forest", "pebble", "cabin",
         "needle", "orchard", "shovel", "violin", "meadow", "copper", "velvet",
         "sparrow", "chimney", "glacier", "pumpkin", "compass"]

NOUN_FRAME = "Here is a word:"


def noun_frames(words):
    return [f"{NOUN_FRAME} {w}" for w in words]


# ---------------------------------------------------------------- model wrapper

class Net:
    """Hook-based access. Works for Qwen3, Llama/SmolLM2, OLMo-2 alike:
    no rope or attention mask is rebuilt by hand."""

    def __init__(self, name, device, tiny=False, random_weights=False):
        self.name = name
        self.device = device
        if tiny:
            from transformers import Qwen3Config, Qwen3ForCausalLM, LlamaConfig, LlamaForCausalLM
            if "a" in name:
                cfg = Qwen3Config(vocab_size=1024, hidden_size=96, num_hidden_layers=12,
                                  num_attention_heads=4, num_key_value_heads=2, head_dim=24,
                                  intermediate_size=192)
                self.net = Qwen3ForCausalLM(cfg)
            else:
                cfg = LlamaConfig(vocab_size=1024, hidden_size=96, num_hidden_layers=8,
                                  num_attention_heads=4, num_key_value_heads=2,
                                  intermediate_size=192)
                self.net = LlamaForCausalLM(cfg)
            self.tok = None
            self._enc = lambda s: [1 + (abs(hash(w)) % 1000) for w in s.split()]
            self._dec = lambda t: f"<{t}>"
        else:
            self.tok = AutoTokenizer.from_pretrained(name)
            dtype = torch.float32 if device == "cpu" else torch.bfloat16
            kw = dict(dtype=dtype, attn_implementation="sdpa")
            if random_weights:
                self.net = AutoModelForCausalLM.from_config(AutoConfig.from_pretrained(name), **kw)
            else:
                self.net = AutoModelForCausalLM.from_pretrained(name, **kw)
            self._enc = lambda s: self.tok.encode(s, add_special_tokens=False)
            self._dec = lambda t: self.tok.decode([t])
        self.net.to(device).eval()
        self.m = self.net.model
        self.layers = self.m.layers
        self.n = len(self.layers)
        self.h = self.net.config.hidden_size

    def enc(self, s):
        return self._enc(s)

    def word(self, t):
        return self._dec(int(t))

    def first_tok(self, answer):
        return self.enc(" " + answer)[0]

    def ids(self, texts):
        rows = [self.enc(t) for t in texts]
        L = max(map(len, rows))
        ids = torch.zeros(len(rows), L, dtype=torch.long, device=self.device)
        for i, r in enumerate(rows):
            ids[i, :len(r)] = torch.tensor(r, device=self.device)
        last = torch.tensor([len(r) - 1 for r in rows], device=self.device)
        return ids, torch.arange(len(rows), device=self.device), last

    # -- hooks ------------------------------------------------------

    def _cap_hook(self, store, key):
        def fn(_mod, _args, out):
            store[key] = out[0] if isinstance(out, tuple) else out
        return fn

    def _inj_hook(self, delta, i, t):
        def fn(_mod, args, kwargs):
            x = args[0]
            y = x.clone()
            y[i, t] = (y[i, t].float() + delta.float()).to(y.dtype)
            return (y,) + args[1:], kwargs
        return fn

    def _inject_point(self, block):
        """Edit the residual AFTER `block` by editing the input of what comes next."""
        return self.layers[block + 1] if block + 1 < self.n else self.m.norm

    @torch.inference_mode()
    def run(self, texts, capture=(), inject=None):
        """One forward pass. capture: blocks whose output residual to keep.
        inject: (block, delta) added to the last real position after `block`."""
        ids, i, t = self.ids(texts)
        store, handles = {}, []
        try:
            for b in capture:
                handles.append(self.layers[b].register_forward_hook(self._cap_hook(store, b)))
            if inject is not None:
                b, delta = inject
                handles.append(self._inject_point(b).register_forward_pre_hook(
                    self._inj_hook(delta, i, t), with_kwargs=True))
            logits = self.net(ids, use_cache=False).logits
        finally:
            for h in handles:
                h.remove()
        out = {b: store[b][i, t].float().cpu() for b in capture}
        return out, logits[i, t].float().cpu()

    @torch.inference_mode()
    def word_states(self, sentences, blocks, batch=8):
        """Residual at the LAST sub-token of each whitespace word.

        Preallocate the exact float32 CPU matrices and gather only the
        requested positions in each hook. Do not retain full per-layer
        sequence tensors and do not concatenate a second copy at the end.
        The base transformer is sufficient; no vocabulary logits are needed.
        """
        blocks = sorted(set(blocks))
        total = anchor_count(sentences)
        if not total or not blocks:
            raise ValueError("word_states requires nonempty anchors and blocks")
        per_block = {b: torch.empty((total, self.h), dtype=torch.float32, device="cpu")
                     for b in blocks}
        cursor = 0
        for s in range(0, len(sentences), batch):
            chunk = sentences[s:s + batch]
            ids, _, _ = self.ids(chunk)
            positions = [self.word_positions(text) for text in chunk]
            if any(len(pos) != len(text.split()) for text, pos in zip(chunk, positions)):
                raise RuntimeError("word-anchor count mismatch")
            row = torch.tensor([r for r, pos in enumerate(positions) for _ in pos],
                               dtype=torch.long, device=self.device)
            col = torch.tensor([p for pos in positions for p in pos],
                               dtype=torch.long, device=self.device)
            end = cursor + len(col)
            handles = []
            def capture(b):
                def hook(_mod, _args, output):
                    hidden = output[0] if isinstance(output, tuple) else output
                    per_block[b][cursor:end].copy_(hidden[row, col].float().cpu())
                return hook
            try:
                for b in blocks:
                    handles.append(self.layers[b].register_forward_hook(capture(b)))
                self.m(ids, use_cache=False)
            finally:
                for h in handles:
                    h.remove()
            cursor = end
        if cursor != total:
            raise RuntimeError(f"captured {cursor} anchors, expected {total}")
        return per_block

    def word_positions(self, text):
        """Index of the final sub-token of each whitespace word."""
        words = text.split()
        pos, prev = [], 0
        for k in range(len(words)):
            L = len(self.enc(" ".join(words[:k + 1])))
            if L <= prev:          # non-monotone merge: reuse previous index
                L = prev + 1
            pos.append(L - 1)
            prev = L
        total = len(self.enc(text))
        return [min(p, total - 1) for p in pos]

    def free(self):
        del self.net, self.m, self.layers
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


# ---------------------------------------------------------------- alignment

def cka(X, Y):
    X = X - X.mean(0, keepdim=True)
    Y = Y - Y.mean(0, keepdim=True)
    # Equivalent linear CKA in sample space, cheaper for a small diagnostic
    # grid than repeated hidden-width square matrix products.
    if X.shape[0] < min(X.shape[1], Y.shape[1]):
        gx, gy = X @ X.T, Y @ Y.T
        xy = (gx * gy).sum()
        xx, yy = gx.norm(), gy.norm()
    else:
        xy = (X.T @ Y).pow(2).sum()
        xx = (X.T @ X).pow(2).sum().sqrt()
        yy = (Y.T @ Y).pow(2).sum().sqrt()
    return float(xy / (xx * yy + 1e-12))


def fit_map(X, Y, mode="whitened", rank=256, lam=0.05):
    """X -> Y, fitted on ordinary prose.

    `procrustes` is the v2 behaviour: a rotation in RAW coordinates. Its
    objective is dominated by the handful of massive residual dimensions, so it
    optimises those and ignores the directions that carry meaning.
    `whitened` fits the same rotation on z-scored coordinates, so every
    dimension counts equally.
    `ridge` is your reduced-rank ridge from experiment.py, well-posed when the
    anchor count is below the width."""
    one = torch.ones(1, X.shape[1])
    if mode == "procrustes":
        sx = (X.mean(0, keepdim=True), one.clone())
        sy = (Y.mean(0, keepdim=True), one.clone())
    else:
        sx = (X.mean(0, keepdim=True), X.std(0, keepdim=True).clamp_min(1e-6))
        sy = (Y.mean(0, keepdim=True), Y.std(0, keepdim=True).clamp_min(1e-6))
    Zx, Zy = (X - sx[0]) / sx[1], (Y - sy[0]) / sy[1]
    if mode == "ridge":
        a = Zx.T @ Zx
        a.diagonal().add_(a.diagonal().mean() * lam + 1e-7)
        L = torch.linalg.cholesky(a)
        c = torch.linalg.solve_triangular(L, Zx.T @ Zy, upper=False)
        u, sv, v = torch.linalg.svd(c, full_matrices=False)
        r = min(rank, len(sv))
        W = torch.linalg.solve_triangular(L.T, u[:, :r] * sv[:r], upper=True) @ v[:r]
    else:
        U, _, Vt = torch.linalg.svd(Zx.T @ Zy, full_matrices=False)
        W = U @ Vt
        if mode == "procrustes":                     # one global scale, as in v2
            W = W * float((Zx @ W * Zy).sum() / ((Zx @ W).pow(2).sum() + 1e-12))
    return dict(mode=mode, sx=sx, sy=sy, W=W)


def apply_state(m, x):
    return ((x - m["sx"][0]) / m["sx"][1]) @ m["W"] * m["sy"][1] + m["sy"][0]


def apply_delta(m, d):
    return ((d / m["sx"][1]) @ m["W"]) * m["sy"][1]


def shuffle_map(m, perm, sign):
    return dict(m, W=m["W"][:, perm] * sign)


def split_families(rel, seed):
    """fit / val / test, disjoint by family. `val` picks the processing
    boundaries and the layer correspondence. `test` is untouched until the end."""
    rng = np.random.default_rng(seed)
    fams = sorted(rel)
    rng.shuffle(fams)
    n_test = max(2, len(fams) // 3)
    test_f, val_f, fit_f = fams[:n_test], fams[n_test:n_test + 1], fams[n_test + 1:]
    pick = lambda fs: [(a, b, f) for f in fs for a, b in rel[f]]
    return pick(fit_f), pick(val_f), pick(test_f), fit_f, val_f, test_f


def standardize(X, stats=None):
    """Neutralise the few massive residual dimensions that make raw CKA and raw
    R2 saturate near 0.95 whichever blocks are compared."""
    if stats is None:
        stats = (X.mean(0, keepdim=True), X.std(0, keepdim=True).clamp_min(1e-6))
    mu, sd = stats
    return (X - mu) / sd, stats


def zero(x, cue):
    return f"Word: {x}\n{cue}:"


def few(x, cue, demos):
    return "".join(f"Word: {a}\n{cue}: {b}\n\n" for a, b in demos) + zero(x, cue)


def shot_prompts(net, op, items, fit_items, rng):
    cue = CUES[op]
    out = []
    for x, _, _ in items:
        pool = [j for j in range(len(fit_items)) if fit_items[j][0] != x]
        js = rng.choice(pool, size=min(5, len(pool)), replace=False)
        out.append(few(x, cue, [(fit_items[j][0], fit_items[j][1]) for j in js]))
    return out


def all_block_pulses(net, op, fit_items, seed, batch=8):
    """The few-shot-minus-bare pulse at EVERY block, two forward passes per batch."""
    blocks = list(range(net.n))
    rng = np.random.default_rng(seed)
    bare_v = {b: [] for b in blocks}
    few_v = {b: [] for b in blocks}
    solved = []
    cue = CUES[op]
    for s0 in range(0, len(fit_items), batch):
        chunk = fit_items[s0:s0 + batch]
        bs, _ = net.run([zero(x, cue) for x, _, _ in chunk], capture=blocks)
        fs, fl = net.run(shot_prompts(net, op, chunk, fit_items, rng), capture=blocks)
        for b in blocks:
            bare_v[b].append(bs[b]); few_v[b].append(fs[b])
        tgt = torch.tensor([net.first_tok(y) for _, y, _ in chunk])
        solved.extend((fl.argmax(-1) == tgt).tolist())
    good = [i for i, ok in enumerate(solved) if ok]
    use = good if len(good) >= 4 else list(range(len(solved)))
    deltas = {b: (torch.cat(few_v[b]) - torch.cat(bare_v[b]))[use].mean(0) for b in blocks}
    return deltas, dict(fit_n=len(solved), few_shot_correct=len(good), used=len(use))


def few_shot_acc(net, op, items, fit_items, seed, batch=8):
    rng = np.random.default_rng(seed + 11)
    tgt = torch.tensor([net.first_tok(y) for _, y, _ in items])
    hits = []
    for s0 in range(0, len(items), batch):
        sl = slice(s0, s0 + batch)
        _, lg = net.run(shot_prompts(net, op, items[sl], fit_items, rng))
        hits.extend((lg.argmax(-1) == tgt[sl]).tolist())
    return float(np.mean(hits))


def native_scan(net, op, deltas, val_items, batch=8):
    """Where does this model's OWN pulse execute? Inject the pulse fitted at
    block b back in at block b, on validation families. The model's own
    functional boundary, not a geometric guess."""
    cue = CUES[op]
    frames = [zero(x, cue) for x, _, _ in val_items]
    tgt = torch.tensor([net.first_tok(y) for _, y, _ in val_items])
    _, base = net.run(frames)
    ix = torch.arange(len(tgt))
    base_lp = float(base.log_softmax(-1)[ix, tgt].mean())
    scan = {}
    for b in range(net.n - 2):
        hits, lps = [], []
        for s0 in range(0, len(frames), batch):
            sl = slice(s0, s0 + batch)
            _, lg = net.run(frames[sl], inject=(b, deltas[b].to(net.device)))
            hits.extend((lg.argmax(-1) == tgt[sl]).tolist())
            lps.append(lg.log_softmax(-1)[torch.arange(lg.shape[0]), tgt[sl]])
        scan[b] = dict(hit=float(np.mean(hits)), lift=float(torch.cat(lps).mean()) - base_lp)
    return scan, base_lp


def within_transplant(net, op, src, delta, val_items, seed, batch=8):
    """Your within-model transplant on validation families: at which block has
    the instruction become an operand-specific answer that hands over?"""
    cue = CUES[op]
    frames = [zero(x, cue) for x, _, _ in val_items]
    tgt = torch.tensor([net.first_tok(y) for _, y, _ in val_items])
    if len(set(tgt.tolist())) < 2:
        return {}
    donors, _ = pair_donors(tgt.tolist(), seed)
    don_tok = tgt[donors]
    blocks = list(range(src + 1, net.n - 1))
    clean, _ = net.run(frames, capture=blocks)
    puls, _ = net.run(frames, capture=blocks, inject=(src, delta.to(net.device)))
    scan = {}
    for b in blocks:
        change = puls[b] - clean[b]
        hits = []
        for s0 in range(0, len(frames), batch):
            sl = slice(s0, s0 + batch)
            v = match_norm(change[donors[s0:s0 + batch]], change[sl])
            _, lg = net.run(frames[sl], inject=(b, v.to(net.device)))
            hits.extend((lg.argmax(-1) == don_tok[sl]).tolist())
        scan[b] = float(np.mean(hits))
    return scan


def pair_donors(targets, seed):
    """Each recipient gets a donor with a different answer token, plus a third
    'other' donor as the wrong-donor control."""
    rng = np.random.default_rng(seed + 157)
    n = len(targets)
    donors, others = [], []
    for i, t in enumerate(targets):
        cand = [j for j in range(n) if targets[j] != t]
        d = int(rng.choice(cand))
        donors.append(d)
        cand2 = [j for j in cand if targets[j] != targets[d]]
        others.append(int(rng.choice(cand2)) if cand2 else d)
    return donors, others


def match_norm(v, ref):
    nv = v.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    return v / nv * ref.norm(dim=-1, keepdim=True)


def score_rows(logits, rec_tok, don_tok, net):
    lp = logits.log_softmax(-1)
    ix = torch.arange(len(logits))
    r, d = lp[ix, rec_tok], lp[ix, don_tok]
    top = logits.argmax(-1)
    return [dict(rec_lp=float(a), don_lp=float(b), margin=float(b - a),
                 top_id=int(g), top=net.word(g))
            for a, b, g in zip(r, d, top)]


def summarise(rows, rec_tok, don_tok):
    return dict(
        n=len(rows),
        rec_hit=float(np.mean([r["top_id"] == int(t) for r, t in zip(rows, rec_tok)])),
        don_hit=float(np.mean([r["top_id"] == int(t) for r, t in zip(rows, don_tok)])),
        mean_rec_lp=float(np.mean([r["rec_lp"] for r in rows])),
        mean_don_lp=float(np.mean([r["don_lp"] for r in rows])),
        mean_margin=float(np.mean([r["margin"] for r in rows])),
    )


def noun_signatures(net, block, words, batch=8):
    """A concept direction per word: its state minus the mean over all words."""
    frames = noun_frames(words)
    vs = []
    for s0 in range(0, len(frames), batch):
        st, _ = net.run(frames[s0:s0 + batch], capture=(block,))
        vs.append(st[block])
    V = torch.cat(vs)
    return V - V.mean(0, keepdim=True)


def noun_transport(net, block, words, vectors, batch=8):
    """Inject a transported concept direction into a neutral frame and ask which
    word's log-probability it raises most. Your Finnish-English protocol:
    retrieval by induced log-probability change among candidates."""
    cand = torch.tensor([net.first_tok(w) for w in words])
    neutral = [NOUN_FRAME] * len(words)
    _, base = net.run(neutral[:1])
    base_lp = base.log_softmax(-1)[0, cand]
    hits, ranks = [], []
    for s0 in range(0, len(words), batch):
        sl = slice(s0, s0 + batch)
        _, lg = net.run(neutral[sl], inject=(block, vectors[sl].to(net.device)))
        shift = lg.log_softmax(-1)[:, cand] - base_lp
        order = shift.argsort(dim=-1, descending=True)
        for row, j in enumerate(range(s0, min(s0 + batch, len(words)))):
            rank = int((order[row] == j).nonzero()[0, 0]) + 1
            ranks.append(rank)
            hits.append(rank == 1)
    return dict(top1=float(np.mean(hits)), mean_rank=float(np.mean(ranks)),
                n=len(words), chance=1.0 / len(words))


def profile(net, op, fit_items, val_items, seed, batch, force_src, force_dst):
    """Find this model's own source and destination boundaries behaviourally."""
    deltas, meta = all_block_pulses(net, op, fit_items, seed, batch)
    scan, base_lp = native_scan(net, op, deltas, val_items, batch)
    if force_src >= 0:
        src = force_src
    else:
        best = max(s["hit"] for s in scan.values())
        if best <= 0:                                   # no block executes it
            src = max(scan, key=lambda b: scan[b]["lift"])
        else:                                           # earliest block at the peak
            src = min(b for b, s in scan.items() if s["hit"] >= best - 1e-9)
    tscan = within_transplant(net, op, src, deltas[src], val_items, seed, batch)
    if force_dst >= 0:
        dst = force_dst
    elif tscan and max(tscan.values()) > 0:
        dst = min(b for b, v in tscan.items() if v >= max(tscan.values()) - 1e-9)
    else:
        dst = min(net.n - 2, src + 3)
    return dict(deltas=deltas, src=int(src), dst=int(dst), pulse_meta=meta,
                native_scan=scan, bare_lp=base_lp, transplant_scan=tscan)


def main(a):
    torch.manual_seed(a.seed)
    device = "cpu" if (a.tiny or not torch.cuda.is_available()) else "cuda"
    out = Path(a.out) / (time.strftime("%Y%m%d-%H%M%S") + "_crossmodel")
    out.mkdir(parents=True, exist_ok=True)
    print(f"device: {device}   out: {out.resolve()}", flush=True)

    rel = RELATIONS[a.op]
    fit_items, val_items, test_items, fit_f, val_f, test_f = split_families(rel, a.seed)
    wrong_fit, _, wrong_test, _, _, _ = split_families(RELATIONS[a.wrong_op], a.seed)
    print(f"op={a.op}  fit={fit_f}  val={val_f}  test={test_f} "
          f"({len(fit_items)}/{len(val_items)}/{len(test_items)} items)", flush=True)

    sentences = [l for l in CALIB if not contaminated(l)]
    if a.calib_file:
        p = Path(a.calib_file)
        if not p.exists():
            raise SystemExit(f"--calib-file {p} not found. Run: python3.13 makecalib.py")
        lines = [l.strip() for l in p.read_text(encoding="utf-8", errors="ignore").split("\n")]
        lines = [l for l in lines if len(l.split()) >= 4]
        kept = [l for l in lines if not contaminated(l)]
        print(f"calibration text: {len(kept)} lines from {p} "
              f"({len(lines) - len(kept)} dropped as task-contaminated)", flush=True)
        if len(kept) < 50:
            raise SystemExit("too few clean calibration lines; supply a larger corpus")
        sentences = kept
    rng0 = np.random.default_rng(a.seed + 5)
    sentences = [sentences[i] for i in rng0.permutation(len(sentences))]
    try:
        cal_fit, cal_held, cal_grid, cal_info = calibration_samples(
            sentences, a.max_calib, a.fit_anchors, a.held_anchors,
            a.grid_anchors, a.max_line_words)
    except ValueError as exc:
        raise SystemExit(f"calibration: {exc}") from exc
    print(f"alignment fit: {cal_info['anchors']:,} / "
          f"{cal_info['available_fit_anchors']:,} available word positions "
          f"({cal_info['fit_lines']} lines); held-out: {cal_info['held_anchors']:,}; "
          f"CKA diagnostic: {cal_info['grid_anchors']:,}", flush=True)

    report = dict(config=vars(a), device=device,
                  families=dict(fit=fit_f, val=val_f, test=test_f),
                  calib=cal_info)
    def checkpoint(phase):
        # Keep valid completed phases even if a later allocation or model fails.
        target = out / "partial_report.json"
        tmp = out / "partial_report.tmp"
        tmp.write_text(json.dumps(dict(report, status="partial", completed_phase=phase),
                                  indent=2, default=str), encoding="utf-8")
        tmp.replace(target)

    checkpoint("calibration_selected")
    cue = CUES[a.op]

    # ---------------- donor ----------------
    print(f"\nloading donor {a.donor}", flush=True)
    A = Net(a.donor if not a.tiny else "a", device, tiny=a.tiny)
    print(f"  {A.n} blocks, hidden {A.h}", flush=True)
    pA = profile(A, a.op, fit_items, val_items, a.seed, a.batch, a.source, a.dest)
    src_A, dst_A = pA["src"], pA["dst"]
    accA = few_shot_acc(A, a.op, test_items, fit_items, a.seed, a.batch)
    print(f"  few-shot on test families: {accA:.0%}", flush=True)
    print(f"  native pulse peaks at B{src_A} "
          f"(hit {pA['native_scan'][src_A]['hit']:.0%}, lift {pA['native_scan'][src_A]['lift']:+.2f} nats)",
          flush=True)
    print(f"  within-model hand-over peaks at B{dst_A}"
          + (f" (donor answer {pA['transplant_scan'][dst_A]:.0%})" if pA["transplant_scan"] else ""),
          flush=True)

    delta_A = pA["deltas"][src_A]
    dW, _ = all_block_pulses(A, a.wrong_op, wrong_fit, a.seed, a.batch)
    delta_A_wrong = dW[src_A]

    A_blocks = sorted({src_A, dst_A})
    bare_A = [zero(x, cue) for x, _, _ in test_items]
    clean_A, _ = A.run(bare_A, capture=(dst_A,))
    puls_A, logit_A = A.run(bare_A, capture=(dst_A,), inject=(src_A, delta_A.to(device)))
    D_A = puls_A[dst_A] - clean_A[dst_A]
    tgt_A = torch.tensor([A.first_tok(y) for _, y, _ in test_items])
    self_hit = float((logit_A.argmax(-1) == tgt_A).float().mean())
    print(f"  donor answers its own pulsed test frames: {self_hit:.0%}", flush=True)

    # Lexical-pressure controls, built in the donor's own space (see controls.py).
    test_tok = {A.first_tok(y) for _, y, _ in test_items}
    class_ids = sorted({A.first_tok(y) for _, y, _ in fit_items + val_items} - test_tok)
    w_frames = [zero(wrong_test[i % len(wrong_test)][0], CUES[a.wrong_op])
                for i in range(len(test_items))]
    cw, _ = A.run(w_frames, capture=(dst_A,))
    pw, _ = A.run(w_frames, capture=(dst_A,), inject=(src_A, delta_A_wrong.to(device)))
    ctrlA = donor_controls(A, D_A, tgt_A, class_ids, pw[dst_A] - cw[dst_A], a.jk)
    share = ctrlA["jshare"]
    rshare = ctrlA["jshare_random"]
    print(f"  lens-vector part of the donor delta: {sum(share)/len(share):.1%} of its squared "
          f"norm vs {sum(rshare)/len(rshare):.1%} for a random vector (k={a.jk}, logit-lens "
          f"stand-in); class vector from {len(class_ids)} fit/val answer tokens", flush=True)

    report["donor"] = dict(model=a.donor, blocks=A.n, hidden=A.h, source=src_A, dest=dst_A,
                           few_shot_acc=accA, pulse=pA["pulse_meta"],
                           pulse_norm=float(delta_A.norm()), pulsed_self_hit=self_hit,
                           native_scan=pA["native_scan"], transplant_scan=pA["transplant_scan"])
    checkpoint("donor_profile")
    print(f"  donor calibration capture (fit + held + small grid, "
          f"{len(A_blocks)} blocks): "
          f"{capture_mib(cal_info['anchors'] + cal_info['held_anchors'] + cal_info['grid_anchors'], len(A_blocks), A.h):.0f} MiB CPU matrices",
          flush=True)
    A_cal_fit = A.word_states(cal_fit, A_blocks, a.batch)
    A_cal_held = A.word_states(cal_held, A_blocks, a.batch)
    A_grid = A.word_states(cal_grid, A_blocks, a.batch) if cal_grid else {}
    noun_A = {b: noun_signatures(A, b, NOUNS, a.batch) for b in A_blocks}
    checkpoint("donor_calibration")
    donor_blocks = A.n
    A.free(); del A

    # ---------------- recipient ----------------
    print(f"\nloading recipient {a.recipient}", flush=True)
    B = Net(a.recipient if not a.tiny else "b", device, tiny=a.tiny)
    print(f"  {B.n} blocks, hidden {B.h}", flush=True)
    if B.h != A_cal_fit[src_A].shape[1]:
        raise SystemExit(f"hidden sizes differ ({A_cal_fit[src_A].shape[1]} vs {B.h}); "
                         "an orthogonal map needs equal widths.")

    pB = profile(B, a.op, fit_items, val_items, a.seed, a.batch, a.rsource, a.rdest)
    src_B, dst_B = pB["src"], pB["dst"]
    accB = few_shot_acc(B, a.op, test_items, fit_items, a.seed, a.batch)
    print(f"  few-shot on test families: {accB:.0%}", flush=True)
    print(f"  native pulse peaks at B{src_B} "
          f"(hit {pB['native_scan'][src_B]['hit']:.0%}, lift {pB['native_scan'][src_B]['lift']:+.2f} nats)",
          flush=True)
    print(f"  within-model hand-over peaks at B{dst_B}"
          + (f" (donor answer {pB['transplant_scan'][dst_B]:.0%})" if pB["transplant_scan"] else ""),
          flush=True)
    delta_B = pB["deltas"][src_B]
    report["recipient"] = dict(model=a.recipient, blocks=B.n, hidden=B.h,
                               source=src_B, dest=dst_B, few_shot_acc=accB,
                               pulse=pB["pulse_meta"], pulse_norm=float(delta_B.norm()),
                               native_scan=pB["native_scan"], transplant_scan=pB["transplant_scan"])

    gates = []
    if accB < a.gate:
        gates.append(f"recipient few-shot {accB:.0%} below gate {a.gate:.0%}")
    if pB["native_scan"][src_B]["hit"] < a.ceiling:
        gates.append(f"recipient's OWN pulse only reaches "
                     f"{pB['native_scan'][src_B]['hit']:.0%} at its best block "
                     f"(ceiling gate {a.ceiling:.0%}) -- a transport null would be uninformative")
    report["gates"] = gates
    for g in gates:
        print(f"  !! {g}", flush=True)

    # ---------------- alignment, reported standardized ----------------
    checkpoint("recipient_profile")
    B_blocks = sorted({src_B, dst_B})
    grid = {}
    if cal_grid:
        # All recipient layers are only needed on the SMALL CKA diagnostic
        # sample. Only the two donor boundaries are ever read from A_grid.
        print(f"  recipient CKA grid: "
              f"{capture_mib(cal_info['grid_anchors'], B.n, B.h):.0f} MiB CPU matrices",
              flush=True)
        B_grid = B.word_states(cal_grid, list(range(B.n)), a.batch)
        for bA in A_blocks:
            As, _ = standardize(A_grid[bA])
            grid[f"A{bA}"] = {str(bB): round(cka(As, standardize(B_grid[bB])[0]), 4)
                              for bB in range(B.n)}
        del B_grid, As
    del A_grid
    print(f"  recipient calibration capture (fit + held, {len(B_blocks)} blocks): "
          f"{capture_mib(cal_info['anchors'] + cal_info['held_anchors'], len(B_blocks), B.h):.0f} MiB CPU matrices",
          flush=True)
    B_cal_fit = B.word_states(cal_fit, B_blocks, a.batch)
    B_cal_held = B.word_states(cal_held, B_blocks, a.batch)

    gen = torch.Generator().manual_seed(a.seed + 812)
    perm = torch.randperm(B.h, generator=gen)
    sign = (2 * torch.randint(2, (B.h,), generator=gen) - 1).float()

    align, qual = {}, {}
    for bA, bB in ((src_A, src_B), (dst_A, dst_B)):
        al = fit_map(A_cal_fit[bA], B_cal_fit[bB], a.map, a.rank)
        align[bA] = al
        P = apply_state(al, A_cal_held[bA])
        Y = B_cal_held[bB]
        r2_raw = 1 - float((P - Y).pow(2).sum() /
                           ((Y - Y.mean(0, keepdim=True)).pow(2).sum() + 1e-12))
        _, st = standardize(B_cal_fit[bB])
        Ps, _ = standardize(P, st); Ys, _ = standardize(Y, st)
        r2s = 1 - float((Ps - Ys).pow(2).sum() /
                        ((Ys - Ys.mean(0, keepdim=True)).pow(2).sum() + 1e-12))
        cosv = float(F.cosine_similarity(P, Y, dim=-1).mean())
        qual[f"A{bA}->B{bB}"] = dict(r2_raw=r2_raw, cos_raw=cosv, r2_standardized=r2s)
        print(f"  map[{a.map}] A{bA}->B{bB}: raw R2={r2_raw:.3f}  "
              f"standardized R2={r2s:+.3f}  cos={cosv:.3f}", flush=True)
        if r2s < a.map_gate:
            report.setdefault("gates", []).append(
                f"map A{bA}->B{bB} standardized R2 {r2s:.3f} below {a.map_gate}")
            print("  !! that map carries little beyond the dominant directions", flush=True)

    report["alignment"] = dict(map=a.map, rank=a.rank, held_out_quality=qual,
                               standardized_cka_grid=grid)
    del A_cal_fit, A_cal_held, B_cal_fit, B_cal_held, P, Y, Ps, Ys
    checkpoint("alignment")

    # ---------------- positive control: does this map carry NOUNS? ----------
    # Your bridges track says concepts transport across models. If they do not
    # transport here, the map is the problem and an operation null means nothing.
    # If they do and the operation does not, that is the real result.
    print("\n  map positive control: transporting concept directions", flush=True)
    nc = {}
    nb = noun_signatures(B, src_B, NOUNS, a.batch)
    nc["native_recipient"] = noun_transport(B, src_B, NOUNS, nb, a.batch)
    tv = apply_delta(align[src_A], noun_A[src_A].to(torch.float32))
    nc["transported"] = noun_transport(B, src_B, NOUNS, match_norm(tv, nb), a.batch)
    sv = apply_delta(shuffle_map(align[src_A], perm, sign),
                     noun_A[src_A].to(torch.float32))
    nc["shuffled_map"] = noun_transport(B, src_B, NOUNS, match_norm(sv, nb), a.batch)
    nc["untransported"] = noun_transport(B, src_B, NOUNS,
                                         match_norm(noun_A[src_A].to(torch.float32), nb), a.batch)
    for k, v in nc.items():
        print(f"    {k:18s} top-1 {v['top1']:5.0%}  mean rank {v['mean_rank']:4.1f}"
              f"  (chance {v['chance']:.0%})", flush=True)
    report["noun_control"] = nc
    if nc["transported"]["top1"] <= max(nc["shuffled_map"]["top1"],
                                        nc["untransported"]["top1"]):
        report.setdefault("gates", []).append(
            "map fails its noun positive control: concepts do not transport, "
            "so an operation null says nothing about operations")
        print("    !! concepts do not transport through this map", flush=True)

    checkpoint("noun_control")
    bare_B = [zero(x, cue) for x, _, _ in test_items]
    tgt_B = torch.tensor([B.first_tok(y) for _, y, _ in test_items])
    donors, others = pair_donors(tgt_B.tolist(), a.seed)
    don_tok = tgt_B[donors]

    # ---------------- hook validation ----------------
    probe = bare_B[:min(4, len(bare_B))]
    c0, lg_clean = B.run(probe, capture=(dst_B,))
    p0, lg_pulse = B.run(probe, capture=(dst_B,), inject=(src_B, delta_B.to(device)))
    _, lg_recon = B.run(probe, capture=(), inject=(dst_B, (p0[dst_B] - c0[dst_B]).to(device)))
    err = float((lg_recon - lg_pulse).abs().max())
    moved = float((lg_pulse - lg_clean).abs().max())
    tol = 0.05 if device == "cpu" else 0.5
    print(f"  hook check: re-injection error {err:.4f} (tol {tol}), "
          f"pulse moves logits by {moved:.3f}", flush=True)
    report["hook_check"] = dict(reinjection_max_err=err, pulse_logit_shift=moved)
    if err > tol:
        raise SystemExit("hook re-injection does not reproduce the pulsed run; aborting")

    shuffled = lambda al: shuffle_map(al, perm, sign)

    # ---------------- Stage A ----------------
    print("\nStage A  transport the instruction pulse", flush=True)
    dA = delta_A.to(torch.float32)
    arms_A = {
        "native_recipient": delta_B,
        "transported": match_norm(apply_delta(align[src_A], dA), delta_B),
        "shuffled_map": match_norm(apply_delta(shuffled(align[src_A]), dA), delta_B),
        "wrong_operation": match_norm(apply_delta(align[src_A],
                                                  delta_A_wrong.to(torch.float32)), delta_B),
        "random_direction": match_norm(F.normalize(torch.randn(B.h, generator=gen), dim=-1),
                                       delta_B),
        "untransported": match_norm(dA, delta_B),
    }
    _, lg = B.run(bare_B)
    rows0 = score_rows(lg, tgt_B, don_tok, B)
    trialsA = {"bare": rows0}
    stageA = {"bare": summarise(rows0, tgt_B, don_tok)}
    for arm, v in arms_A.items():
        rows = []
        for s0 in range(0, len(bare_B), a.batch):
            sl = slice(s0, s0 + a.batch)
            _, l2 = B.run(bare_B[sl], inject=(src_B, v.to(device)))
            rows.extend(score_rows(l2, tgt_B[sl], don_tok[sl], B))
        trialsA[arm] = rows
        stageA[arm] = summarise(rows, tgt_B, don_tok)
    for arm, s in stageA.items():
        print(f"  {arm:18s} hit {s['rec_hit']:5.0%}  "
              f"{s['mean_rec_lp'] - stageA['bare']['mean_rec_lp']:+6.2f} nats vs bare", flush=True)
    report["stage_A"] = stageA
    checkpoint("stage_A")

    # ---------------- Stage B ----------------
    print("\nStage B  transport the induced change (donor ran a different operand)", flush=True)
    clean_B, bare_logits = B.run(bare_B, capture=(dst_B,))
    puls_B, _ = B.run(bare_B, capture=(dst_B,), inject=(src_B, delta_B.to(device)))
    own_B = puls_B[dst_B] - clean_B[dst_B]
    T = apply_delta(align[dst_A], D_A.to(torch.float32))
    Tsh = apply_delta(shuffled(align[dst_A]), D_A.to(torch.float32))
    noise = F.normalize(torch.randn(len(test_items), B.h, generator=gen), dim=-1)
    arms_B = {
        "own_recipient_change": own_B,
        "transported_donor": match_norm(T[donors], own_B),
        "transported_other": match_norm(T[others], own_B),
        "shuffled_map_donor": match_norm(Tsh[donors], own_B),
        "random_direction": match_norm(noise, own_B),
        "untransported_donor": match_norm(D_A[donors].to(torch.float32), own_B),
    }
    # --- what KIND of thing crossed? every arm below is norm-matched to own_B ---
    tr = lambda v: apply_delta(align[dst_A], v.to(torch.float32))
    n_items = len(test_items)
    arms_B.update({
        "same_operand": match_norm(T, own_B),                       # Qwen ran THIS operand
        "wrong_operation": match_norm(tr(ctrlA["D_wrong"]), own_B), # Qwen ran the other op
        "lexical_donor_token": match_norm(tr(ctrlA["donor_tok"])[donors], own_B),
        "lexical_class": match_norm(tr(ctrlA["class_vec"][None].expand(n_items, -1)), own_B),
        "jspace_part_donor": match_norm(tr(ctrlA["jcomp"])[donors], own_B),
        "nonjspace_part_donor": match_norm(tr(ctrlA["jrest"])[donors], own_B),
    })
    rows0 = score_rows(bare_logits, tgt_B, don_tok, B)
    trialsB = {"bare": rows0}
    stageB = {"bare": summarise(rows0, tgt_B, don_tok)}
    for arm, v in arms_B.items():
        rows = []
        for s0 in range(0, len(test_items), a.batch):
            sl = slice(s0, s0 + a.batch)
            _, l2 = B.run(bare_B[sl], inject=(dst_B, v[sl].to(device)))
            rows.extend(score_rows(l2, tgt_B[sl], don_tok[sl], B))
        trialsB[arm] = rows
        stageB[arm] = summarise(rows, tgt_B, don_tok)
    for arm, s in stageB.items():
        print(f"  {arm:22s} donor {s['don_hit']:5.0%}  recipient {s['rec_hit']:5.0%}  "
              f"margin {s['mean_margin']:+.2f}", flush=True)
    report["stage_B"] = stageB
    report["lexical_controls"] = dict(
        jspace_variance_share=ctrlA["jshare"], jspace_share_random=ctrlA["jshare_random"],
        k=a.jk, class_tokens=len(class_ids),
        note="logit-lens stand-in for Jacobian-lens vectors; all arms norm-matched to "
             "the recipient's native change, not to equal pressure in the donor")
    (out / "trials.json").write_text(json.dumps(dict(
        config=dict(op=a.op, map=a.map, seed=a.seed, donor=a.donor, recipient=a.recipient),
        items=[dict(word=x, answer=y, family=f, donor=int(donors[i]), other=int(others[i]),
                    rec_tok=int(tgt_B[i]), don_tok=int(don_tok[i]),
                    donor_word=test_items[donors[i]][0], donor_answer=test_items[donors[i]][1])
               for i, (x, y, f) in enumerate(test_items)],
        stage_A=trialsA, stage_B=trialsB), default=str), encoding="utf-8")
    report["chance_donor_hit"] = 1.0 / max(1, len(set(tgt_B.tolist())))

    def peak(d):
        ns = {int(k): v for k, v in d["native_scan"].items()}
        ts = {int(k): v for k, v in d["transplant_scan"].items()}
        pk = max(ns, key=lambda b: (ns[b]["hit"], ns[b]["lift"]))
        hd = min([b for b, v in ts.items() if v >= 1.0], default=None)
        return dict(blocks=d["blocks"], execute_peak=pk, execute_depth=pk / d["blocks"],
                    handover=hd, handover_depth=None if hd is None else hd / d["blocks"],
                    gap_blocks=None if hd is None else hd - pk)
    report["boundaries"] = dict(donor=peak(report["donor"]),
                                recipient=peak(report["recipient"]),
                                note="val families only; one seed")
    bd, br = report["boundaries"]["donor"], report["boundaries"]["recipient"]
    print(f"\nBoundaries  donor executes at depth {bd['execute_depth']:.3f} "
          f"(B{bd['execute_peak']}/{bd['blocks']}), hands over at {bd['handover_depth']}")
    print(f"            recip executes at depth {br['execute_depth']:.3f} "
          f"(B{br['execute_peak']}/{br['blocks']}), hands over at {br['handover_depth']}")
    print(f"            gap peak->handover: {bd['gap_blocks']} vs {br['gap_blocks']} blocks", flush=True)

    report["status"] = "complete"
    target = out / "report.json"
    tmp = out / "report.tmp"
    tmp.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    tmp.replace(target)
    (out / "partial_report.json").unlink(missing_ok=True)
    n = stageB["bare"]["n"]
    b0 = stageB["bare"]["mean_rec_lp"]
    print(f"\nWHAT CROSSED?  Stage B, recipient's OWN operand (n={n}); every arm norm-matched",
          flush=True)
    print(f"  {'arm':22s} {'correct':>9s} {'lift':>9s}   built from", flush=True)
    kinds = [
        ("own_recipient_change",   "SmolLM's own pulse (ceiling)"),
        ("same_operand",           "Qwen delta, SAME operand, through the map"),
        ("transported_donor",      "Qwen delta, same operation / DIFFERENT operand"),
        ("transported_other",      "Qwen delta, same operation / third operand"),
        ("wrong_operation",        "Qwen delta from the OTHER operation"),
        ("lexical_class",          "Qwen unembedding mean over the answer CLASS (no delta)"),
        ("lexical_donor_token",    "Qwen unembedding row of the donor's one answer token"),
        ("jspace_part_donor",      "delta's lens-vector part only"),
        ("nonjspace_part_donor",   "delta minus its lens-vector part"),
        ("shuffled_map_donor",     "same delta, shuffled map"),
        ("random_direction",       "random"),
    ]
    for arm, what in kinds:
        st = stageB[arm]
        print(f"  {arm:22s} {round(st['rec_hit'] * n):>4d}/{n:<4d} "
              f"{st['mean_rec_lp'] - b0:+8.2f}   {what}", flush=True)
    key = stageB["transported_donor"]
    ceil = stageB["own_recipient_change"]
    if report.get("gates") or ceil["rec_hit"] < 0.4:
        print("  -> NO READING: a gate failed or the recipient's own change does not reach "
              "40%, so there is nothing to compare against", flush=True)
    else:
        print("  Paired lift contrasts (different-operand delta minus control):", flush=True)
        for arm in ("wrong_operation", "shuffled_map_donor", "lexical_class",
                    "lexical_donor_token", "transported_other", "same_operand"):
            difference = key["mean_rec_lp"] - stageB[arm]["mean_rec_lp"]
            print(f"    vs {arm:22s} {difference:+.2f} nats", flush=True)
        print("  Different same-operation donors may produce similar effects if the "
              "operation-associated response transfers independently of the operand.", flush=True)
        print("  Donor-answer binding is a separate hypothesis; a third operand is "
              "not a negative control for generic operation transfer.", flush=True)
        print("  Lexical arms are approximate, unvalidated output-pressure proxies. "
              "Wrong operations can also differ in answer categories. Pool seeds; "
              "these contrasts alone do not prove executable operation transfer.", flush=True)
    print(f"  (chance for the donor's answer: {report['chance_donor_hit']:.0%}; "
          f"per-trial rows are in trials.json)", flush=True)
    if report["gates"]:
        print("GATES FAILED -- this run does not test the hypothesis:", flush=True)
        for g in report["gates"]:
            print(f"  - {g}", flush=True)
    print(f"written: {(out / 'report.json').resolve()}", flush=True)
    return report


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--donor", default="Qwen/Qwen3-1.7B")
    p.add_argument("--recipient", default="HuggingFaceTB/SmolLM2-1.7B")
    p.add_argument("--op", default="capital", choices=list(CUES))
    p.add_argument("--wrong-op", default=None, choices=list(CUES),
                   help="distinct wrong-operation control (default: the other task)")
    p.add_argument("--source", type=int, default=-1, help="override donor source block")
    p.add_argument("--dest", type=int, default=-1, help="override donor dest block")
    p.add_argument("--rsource", type=int, default=-1, help="override recipient source block")
    p.add_argument("--rdest", type=int, default=-1, help="override recipient dest block")
    p.add_argument("--gate", type=float, default=0.25)
    p.add_argument("--ceiling", type=float, default=0.40,
                   help="recipient's own-pulse accuracy below which a null means nothing")
    p.add_argument("--map-gate", type=float, default=0.10,
                   help="standardized held-out R2 below which the map is noise")
    p.add_argument("--map", default="whitened",
                   choices=["whitened", "ridge", "procrustes"],
                   help="whitened: rotation on z-scored coords (default). "
                        "ridge: reduced-rank ridge. procrustes: v2 raw rotation.")
    p.add_argument("--rank", type=int, default=256, help="rank for --map ridge")
    p.add_argument("--jk", type=int, default=25,
                   help="lens tokens per delta for the verbalizable/non-verbalizable split")
    p.add_argument("--calib-file", default=None,
                   help="plain text, one sentence per line. Must not contain the task.")
    p.add_argument("--max-calib", type=int, default=20000,
                   help="maximum candidate lines before separate anchor caps")
    p.add_argument("--fit-anchors", type=int, default=16384,
                   help="maximum fit word positions (default 16384)")
    p.add_argument("--held-anchors", type=int, default=4096,
                   help="maximum held-out word positions (default 4096)")
    p.add_argument("--grid-anchors", type=int, default=512,
                   help="maximum held-out CKA word positions; 0 skips grid (default 512)")
    p.add_argument("--max-line-words", type=int, default=96,
                   help="limit words per calibration forward-pass sentence")
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="runs")
    p.add_argument("--tiny", action="store_true", help="random weights, plumbing check only")
    a = p.parse_args(argv)
    if a.wrong_op is None:
        a.wrong_op = next(op for op in CUES if op != a.op)
    if a.wrong_op == a.op:
        p.error("--wrong-op must differ from --op")
    if a.batch < 1:
        p.error("--batch must be positive")
    if a.max_calib < 2 or min(a.fit_anchors, a.held_anchors) < 2:
        p.error("need >=2 candidate lines, fit anchors and held-out anchors")
    if a.grid_anchors < 0 or a.grid_anchors == 1 or a.max_line_words < 1:
        p.error("--grid-anchors must be 0 or >=2; --max-line-words must be positive")
    return a


if __name__ == "__main__":
    main(parse())