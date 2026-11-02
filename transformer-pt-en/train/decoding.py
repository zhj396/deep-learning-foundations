"""Autoregressive decoding: greedy and beam search.

Both decoders re-run the full decoder stack over the growing target
sequence at every step (no KV cache): O(t^2) compute per sequence, but
simple to verify and fast enough at max_len=128.

Both accept a raw model or a DDP wrapper (unwrapped via .module), and both
keep PAD out of the distribution they sample from: the PAD row of the tied
output projection receives no gradient (padded targets are masked out of the
loss), so it stays wherever it was initialised and is free to win an argmax
mid-sentence, which reads as a silently truncated translation. The rows they
return are cut at the first EOS and right-padded with PAD.
"""

import torch


def _ban_pad(scores: torch.Tensor, pad_idx: int) -> torch.Tensor:
    """Rule PAD out of a score row so it can never be the argmax.

    dtype.min rather than -inf: this runs under autocast, where a -1e9
    assignment saturates the half tensor to -inf and leaks a NaN into the
    log_softmax of any beam that was already finished.
    """
    scores[:, pad_idx] = torch.finfo(scores.dtype).min
    return scores


@torch.no_grad()
def greedy_decode_batch(
    model,
    src_tokens: torch.Tensor,
    max_len: int,
    bos_idx: int,
    eos_idx: int,
    pad_idx: int,
    device: torch.device = None,
) -> torch.Tensor:
    """Greedy decoding. src_tokens: (B, src_len) -> decoded: (B, <=max_len).

    Finished sequences are frozen by emitting PAD after their EOS.
    """
    m = model.module if hasattr(model, "module") else model
    m.eval()
    device = src_tokens.device if device is None else device
    B = src_tokens.size(0)

    # ---- encode once ----
    src_mask = m.make_src_mask(src_tokens, pad_idx)
    memory = m.encoder(src_tokens, src_mask)

    ys = torch.full((B, 1), bos_idx, dtype=torch.long, device=device)
    finished = torch.zeros(B, dtype=torch.bool, device=device)

    for _ in range(max_len - 1):
        # no look-ahead mask needed: ys only ever contains past tokens
        out = m.decoder(ys, memory, tgt_mask=None, memory_mask=src_mask)
        logits = _ban_pad(m.out(out[:, -1]), pad_idx)  # (B, vocab)
        next_tokens = logits.argmax(dim=-1)      # (B,)
        next_tokens = next_tokens.masked_fill(finished, pad_idx)

        ys = torch.cat([ys, next_tokens.unsqueeze(1)], dim=1)
        finished |= next_tokens == eos_idx

        if finished.all():
            break

    return ys


@torch.no_grad()
def beam_decode_batch(
    model,
    src_tokens: torch.Tensor,
    max_len: int,
    bos_idx: int,
    eos_idx: int,
    pad_idx: int,
    beam_size: int = 5,
    length_penalty: float = 1.0,
    device: torch.device = None,
) -> torch.Tensor:
    """fairseq/HF-aligned beam search. src_tokens: (B, src_len) -> (B, <=max_len).

    Ranking uses the fairseq length penalty ((len + 5) / 6)^alpha form,
    simplified to (len + 5)^alpha, applied to **each beam's own** hypothesis
    length: alpha = 1 is the per-token average, alpha < 1 mildly favours short
    hypotheses, alpha = 0 is the raw cumulative score. The length a finished
    beam ended with is frozen at its EOS step -- counting the parked EOS
    tokens instead would hand every beam the same denominator, which makes the
    penalty a no-op and silently turns alpha = 0.6 into alpha = 0: the
    strongest possible bias toward whichever beam dared to stop first.
    Finished beams are parked on EOS at cost 0 so they stay valid candidates
    without expanding. Unlike fairseq they are never moved out of the beam
    into a done-hypothesis pool, so the beam width also bounds how many
    finished candidates can still be around for the final comparison -- with
    the penalty applied, a finished beam is only pushed out by continuations
    that genuinely score better per token.
    """
    m = model.module if hasattr(model, "module") else model
    m.eval()
    device = src_tokens.device if device is None else device
    B = src_tokens.size(0)

    # ---- encode once, replicate per beam ----
    src_mask = m.make_src_mask(src_tokens, pad_idx)
    memory = m.encoder(src_tokens, src_mask)
    memory = memory.repeat_interleave(beam_size, dim=0)
    src_mask = src_mask.repeat_interleave(beam_size, dim=0)

    ys = torch.full((B * beam_size, 1), bos_idx, dtype=torch.long, device=device)

    # all beams but the first start at -inf so step 1 doesn't duplicate
    beam_scores = torch.zeros(B, beam_size, device=device)
    beam_scores[:, 1:] = -1e9
    beam_scores = beam_scores.view(-1)  # (B*beam,)

    finished = torch.zeros(B * beam_size, dtype=torch.bool, device=device)
    # tokens per beam (BOS included, up to and including its EOS), frozen once
    # the beam finishes: the parked EOS tail that follows is not part of it
    hyp_len = torch.ones(B * beam_size, device=device)
    vocab_size = m.out.weight.size(0)
    alpha = float(length_penalty)

    for _ in range(1, max_len):
        logits = _ban_pad(
            m.out(m.decoder(ys, memory, tgt_mask=None, memory_mask=src_mask)[:, -1]),
            pad_idx,
        )
        log_probs = torch.log_softmax(logits, dim=-1)

        # finished beams cannot expand: park them on EOS at cost 0
        log_probs[finished] = -1e9
        log_probs[finished, eos_idx] = 0.0

        scores = log_probs + beam_scores.unsqueeze(1)

        # normalise by the length the RESULTING candidate would have:
        # continuing beams gain a token this step, finished ones keep the
        # length they stopped at
        cand_len = torch.where(
            finished, hyp_len, torch.full_like(hyp_len, float(ys.size(1) + 1))
        )
        norm_scores = (scores / (cand_len + 5.0).pow(alpha).unsqueeze(1)).view(
            B, beam_size * vocab_size
        )
        scores = scores.view(B, beam_size * vocab_size)

        topk_norm, topk_ids = norm_scores.topk(beam_size, dim=1)
        topk_scores = scores.gather(1, topk_ids)

        beam_ids = topk_ids // vocab_size
        token_ids = topk_ids % vocab_size

        # gather source beams per batch element
        offset = torch.arange(B, device=device).unsqueeze(1) * beam_size
        flat_beam_ids = (beam_ids + offset).view(-1)

        ys = torch.cat([ys[flat_beam_ids], token_ids.view(-1, 1)], dim=1)
        beam_scores = topk_scores.view(-1)
        was_finished = finished[flat_beam_ids]
        # a beam that is still running sits at the new sequence length (which
        # covers one that just emitted its EOS); a finished one keeps the
        # length it stopped at, however long its parked EOS tail gets
        hyp_len = torch.where(
            was_finished,
            hyp_len[flat_beam_ids],
            torch.full_like(hyp_len, float(ys.size(1))),
        )
        finished = was_finished | (token_ids.view(-1) == eos_idx)

        if finished.view(B, beam_size).all(dim=1).all():
            break

    # ---- final selection: best length-normalised beam per example ----
    ys = ys.view(B, beam_size, -1)
    beam_scores = beam_scores.view(B, beam_size)
    lengths = hyp_len.view(B, beam_size)

    norm_scores = beam_scores / (lengths + 5.0).pow(alpha)
    best_ids = norm_scores.argmax(dim=1)

    # cut each hypothesis after its own EOS and PAD the parked tail away, so
    # the rows handed back follow the same contract as greedy decoding
    parked = (
        torch.arange(ys.size(2), device=device).view(1, 1, -1)
        >= lengths.long().unsqueeze(2)
    )
    ys = ys.masked_fill(parked, pad_idx)
    return ys[torch.arange(B, device=device), best_ids]
