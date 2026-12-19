"""Lexical-pressure controls for Stage B.

Question these answer: when a late pulse-induced change from Qwen raises the
recipient's correct answer, did an OPERATION cross, or only OUTPUT PRESSURE
toward a kind of token (which the noun control already shows crosses)?

Everything here is built inside the donor, in the donor's own space, then sent
through the same frozen residual map as the real delta.

Logit-lens stand-ins are used for the paper's Jacobian-lens vectors. The
Jacobian lens (Gurnee, Sofroniew et al. 2026, "Verbalizable Representations
Form a Global Workspace in Language Models") averages the true Jacobian of the
final residual over a corpus; the logit lens is its J = I special case, which
that paper says tracks it closely only in the last several layers. So the
split below is a rough, cheap version of theirs, not a replication.
"""
import torch


@torch.no_grad()
def unembed_vectors(net, token_ids):
    """Direction in the PRE-norm residual that raises each token's logit to first
    order: W_U[t] * g, with g the final norm weight. Rows are [n_tokens, hidden]."""
    W, g = net.net.lm_head.weight, net.m.norm.weight
    idx = torch.as_tensor(list(token_ids), device=W.device, dtype=torch.long)
    return (W[idx].float() * g.float()).cpu()


@torch.no_grad()
def logit_scores(net, D):
    """Logit-lens score of every vocabulary token for each row of D ([n, hidden])."""
    W, g = net.net.lm_head.weight, net.m.norm.weight
    x = D.to(W.device).to(W.dtype) * g
    return (x @ W.T).float()


@torch.no_grad()
def nnls_fista(A, b, iters=600):
    """argmin_{c>=0} ||A c - b||^2 by accelerated projected gradient. A: [h, k]."""
    A, b = A.double(), b.double()
    G, q = A.T @ A, A.T @ b
    L = float(torch.linalg.eigvalsh(G).max()) + 1e-12
    c = torch.zeros(A.shape[1], dtype=torch.float64)
    y, t = c.clone(), 1.0
    for _ in range(iters):
        c_new = (y - (G @ y - q) / L).clamp_min(0)
        t_new = (1 + (1 + 4 * t * t) ** 0.5) / 2
        y = c_new + ((t - 1) / t_new) * (c_new - c)
        c, t = c_new, t_new
    return c


@torch.no_grad()
def jspace_split(net, D, k=25):
    """Split each row of D into a part expressible as a sparse NON-NEGATIVE
    combination of k lens vectors (the 'verbalizable' part) and the remainder.
    The k tokens are the top-k by logit-lens score of that row."""
    comp = torch.zeros_like(D, dtype=torch.float32)
    for i in range(D.shape[0]):
        top = logit_scores(net, D[i:i + 1])[0].topk(k).indices.tolist()
        V = unembed_vectors(net, top)                   # [k, hidden]
        c = nnls_fista(V.T, D[i])
        comp[i] = (V.T.double() @ c).float()
    rest = D.float() - comp
    share = (comp.pow(2).sum(-1) / D.float().pow(2).sum(-1).clamp_min(1e-12)).tolist()
    return comp, rest, share


@torch.no_grad()
def donor_controls(net, D_A, tgt_A, class_ids, D_A_wrong, k=25):
    """Everything the recipient side needs, computed while the donor is loaded."""
    comp, rest, share = jspace_split(net, D_A, k)
    # A lens share only means something next to what a RANDOM delta of the same
    # shape achieves: k vectors out of `hidden` dimensions capture some of anything.
    gen = torch.Generator().manual_seed(0)
    _, _, share_random = jspace_split(net, torch.randn(D_A.shape, generator=gen), k)
    return dict(jshare_random=share_random,
        
        donor_tok=unembed_vectors(net, tgt_A.tolist()),            # one token's pressure
        class_vec=unembed_vectors(net, class_ids).mean(0),         # the whole class's pressure
        jcomp=comp, jrest=rest, jshare=share,
        D_wrong=D_A_wrong.float(),
    )
