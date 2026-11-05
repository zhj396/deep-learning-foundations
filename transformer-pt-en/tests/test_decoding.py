"""Greedy and beam decoding invariants (tiny random model, CPU)."""

import torch
import torch.nn as nn

from decoding import beam_decode_batch, greedy_decode_batch

BOS, EOS, PAD, VOCAB = 2, 3, 0, 32


def _src(batch=2, length=5, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randint(4, VOCAB, (batch, length), generator=g)


def test_greedy_shape_and_bos(tiny_model):
    out = greedy_decode_batch(
        tiny_model, _src(), max_len=7, bos_idx=BOS, eos_idx=EOS, pad_idx=PAD
    )
    assert out.shape[0] == 2
    assert out.shape[1] <= 7
    assert (out[:, 0] == BOS).all()
    assert (out >= 0).all() and (out < VOCAB).all()


def test_greedy_deterministic(tiny_model):
    src = _src(seed=1)
    a = greedy_decode_batch(tiny_model, src, max_len=6, bos_idx=BOS, eos_idx=EOS, pad_idx=PAD)
    b = greedy_decode_batch(tiny_model, src, max_len=6, bos_idx=BOS, eos_idx=EOS, pad_idx=PAD)
    assert torch.equal(a, b)


def test_forced_eos_terminates_immediately(tiny_model):
    """With an output head that always picks EOS, decoding stops after 1 step."""
    eos_out = nn.Linear(tiny_model.out.in_features, VOCAB)
    nn.init.zeros_(eos_out.weight)
    nn.init.zeros_(eos_out.bias)
    with torch.no_grad():
        eos_out.bias[EOS] = 10.0
    tiny_model.out = eos_out

    out = greedy_decode_batch(
        tiny_model, _src(seed=2), max_len=8, bos_idx=BOS, eos_idx=EOS, pad_idx=PAD
    )
    assert out.shape[1] == 2
    assert (out[:, 1] == EOS).all()


def test_beam_size_one_matches_greedy(tiny_model):
    src = _src(seed=3)
    g = greedy_decode_batch(tiny_model, src, max_len=6, bos_idx=BOS, eos_idx=EOS, pad_idx=PAD)
    b = beam_decode_batch(
        tiny_model, src, max_len=6, bos_idx=BOS, eos_idx=EOS, pad_idx=PAD, beam_size=1
    )

    def prefix_before_special(row):
        out = []
        for t in row.tolist():
            if t in (EOS, PAD):
                break
            out.append(t)
        return out

    for gr, br in zip(g, b):
        assert prefix_before_special(gr) == prefix_before_special(br)


def test_beam_output_valid(tiny_model):
    out = beam_decode_batch(
        tiny_model, _src(seed=4), max_len=7,
        bos_idx=BOS, eos_idx=EOS, pad_idx=PAD,
        beam_size=3, length_penalty=0.6,
    )
    assert out.shape[0] == 2
    assert out.shape[1] <= 7
    assert (out[:, 0] == BOS).all()
    assert (out >= 0).all() and (out < VOCAB).all()


# -------------------------
# Length penalty and the PAD ban, on a model whose beams are exact
# -------------------------
# A Markov "model" -- the next-token distribution depends only on the last
# token -- so hypothesis scores are hand-computable instead of data-dependent.
# Two branches from BOS:
#   short: BOS -> A -> EOS         logp = -0.511 - 0.105 = -0.616, len 3
#   long:  BOS -> B -> C -> D -> EOS  logp = -0.916 + 0 + 0 + 0 = -0.916, len 5
# The short one wins on the raw score, the long one has the better per-token
# average, so which of them the search returns says whether alpha does anything.
_T_V, _T_A, _T_B, _T_C, _T_D = 8, 4, 5, 6, 7
_TOK = {"PAD": PAD, "UNK": 1, "BOS": BOS, "EOS": EOS,
        "A": _T_A, "B": _T_B, "C": _T_C, "D": _T_D}


def _lp(**probs):
    """One row of next-token log-probabilities, normalised so log_softmax is a
    no-op on it (otherwise the -1e9 filler would shift every value)."""
    row = torch.full((_T_V,), -1e9)
    for name, p in probs.items():
        row[_TOK[name]] = torch.tensor(float(p)).log()
    return row - torch.logsumexp(row, -1)


class _MarkovModel(nn.Module):
    """Stands in for a Transformer for the decoding contract only."""

    def __init__(self, table):
        super().__init__()
        self.register_buffer("table", table)
        self.out = nn.Linear(table.size(0), table.size(0), bias=False)
        with torch.no_grad():  # one-hot input -> logits = table[last token]
            self.out.weight.copy_(table.t())

    def make_src_mask(self, src_tokens, pad_idx=PAD):
        return src_tokens == pad_idx

    def encoder(self, src_tokens, src_mask):
        return torch.zeros(src_tokens.size(0), src_tokens.size(1), self.table.size(0))

    def decoder(self, ys, memory, tgt_mask=None, memory_mask=None):
        onehot = torch.zeros(ys.size(0), ys.size(1), self.table.size(0), device=ys.device)
        onehot.scatter_(2, ys.unsqueeze(-1), 1.0)
        return onehot


def _two_branch_model():
    return _MarkovModel(torch.stack([
        _lp(A=1.0),              # PAD: never reached
        _lp(A=1.0),              # UNK: never reached
        _lp(A=0.6, B=0.4),       # BOS: the two branches
        _lp(A=1.0),              # EOS: finished beams are forced, not sampled
        _lp(EOS=0.9, A=0.1),     # A: end (short) or loop (expensive)
        _lp(C=1.0),              # B
        _lp(D=1.0),              # C
        _lp(EOS=1.0),            # D: end (long)
    ]))


def _beam(model, alpha, beam_size=2, max_len=8, batch=1):
    src = torch.full((batch, 3), _TOK["BOS"], dtype=torch.long)
    return beam_decode_batch(
        model, src, max_len=max_len, bos_idx=BOS, eos_idx=EOS, pad_idx=PAD,
        beam_size=beam_size, length_penalty=alpha, device=torch.device("cpu"),
    )


SHORT = [_TOK["BOS"], _TOK["A"], _TOK["EOS"]]
LONG = [_TOK["BOS"], _TOK["B"], _TOK["C"], _TOK["D"], _TOK["EOS"]]


def _hyp(row):
    """Tokens up to the first EOS, i.e. the hypothesis a scorer would read."""
    return [t for t in row.tolist() if t != PAD]


def test_length_penalty_switches_which_beam_wins():
    """alpha must actually rank: raw score at 0, per-token average above 1.

    A constant denominator makes the penalty a no-op, which is alpha = 0 --
    the strongest possible preference for whichever beam stopped first,
    whatever the flag said.
    """
    assert _hyp(_beam(_two_branch_model(), 0.0)[0]) == SHORT
    assert _hyp(_beam(_two_branch_model(), 0.6)[0]) == SHORT
    assert _hyp(_beam(_two_branch_model(), 2.0)[0]) == LONG


def test_beam_truncates_hypotheses_instead_of_parking_them_on_eos():
    """The EOS that holds a finished beam in place is bookkeeping, not output.

    Left in the row, it is a string of EOS tokens the scorer has to know to
    drop, and it inflates the length the penalty divides by.
    """
    row = _beam(_two_branch_model(), 0.0)[0]
    assert row[:3].tolist() == SHORT
    assert (row[3:] == PAD).all(), "everything after the first EOS must be PAD"


def test_pad_is_never_decoded_as_a_token():
    """The PAD row of a tied output projection gets no gradient (padded targets
    are masked out of the loss), so it is an untrained direction that is free
    to win an argmax; a hypothesis that contains it is silently misaligned."""
    trap = _MarkovModel(torch.stack([
        _lp(A=1.0), _lp(A=1.0),
        _lp(PAD=0.99, A=0.01),   # PAD overwhelmingly the "best" next token
        _lp(A=1.0), _lp(EOS=1.0), _lp(C=1.0), _lp(D=1.0), _lp(EOS=1.0),
    ]))
    src = torch.full((2, 3), _TOK["BOS"], dtype=torch.long)
    common = dict(max_len=6, bos_idx=BOS, eos_idx=EOS, pad_idx=PAD,
                  device=torch.device("cpu"))

    for out in (greedy_decode_batch(trap, src, **common),
                _beam(trap, 0.6, batch=2)):
        for row in out:
            hyp = _hyp(row)
            assert hyp[0] == BOS and PAD not in hyp[1:]
            assert hyp[-1] == EOS, "the only PAD allowed is the tail after EOS"
