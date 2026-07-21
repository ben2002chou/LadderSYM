"""Cached, token-yielding greedy decoder for the external LadderSym model.

The upstream ``models.laddersym_t5.T5ForConditionalGeneration.generate``
replays the entire decoder prefix for every generated token. This optional
module leaves that implementation unchanged, preserves its greedy decoding
semantics, retains the decoder KV cache, and exposes a token hook for future
WebSocket or server-sent-event delivery.
"""

from __future__ import annotations

from collections.abc import Callable
from time import perf_counter
from typing import Any

import torch


TokenCallback = Callable[[torch.Tensor, int, float], None]


@torch.no_grad()
def cached_greedy_generate(
    model: Any,
    mistake_inputs: torch.Tensor,
    score_inputs: torch.Tensor,
    *,
    decoder_input_ids: torch.Tensor | None = None,
    decoder_attention_mask: torch.Tensor | None = None,
    max_length: int = 256,
    on_token: TokenCallback | None = None,
    **kwargs: Any,
) -> torch.Tensor:
    """Generate greedily while caching decoder state after the prompt prefill.

    The first generated token is available after one encoder pass plus one
    decoder prefill.  Subsequent tokens consume a single decoder token each.
    Returned IDs intentionally retain the one leading token expected by the
    existing ``InferenceHandler._postprocess_batch`` contract.
    """

    if mistake_inputs.shape[0] != score_inputs.shape[0]:
        raise ValueError("mistake and score batch sizes must match")
    batch_size = int(mistake_inputs.shape[0])
    device = mistake_inputs.device
    eos_token_id = int(kwargs.get("eos_token_id", model.config.eos_token_id))
    pad_token_id = int(kwargs.get("pad_token_id", model.config.pad_token_id))

    if model.use_prompt and decoder_input_ids is not None:
        prompt_ids = decoder_input_ids
        prompt_mask = decoder_attention_mask
        if prompt_mask is None:
            prompt_mask = torch.ones_like(prompt_ids, dtype=torch.long)
        initial_prompt_lengths = prompt_mask.sum(dim=1).tolist()
    else:
        prompt_ids = torch.full(
            (batch_size, 1), model.config.decoder_start_token_id, dtype=torch.long, device=device
        )
        prompt_mask = torch.ones_like(prompt_ids, dtype=torch.long)
        initial_prompt_lengths = [0] * batch_size

    started = perf_counter()
    encoder_hidden_states = model.encoder(
        reference_inputs=score_inputs, mistake_inputs=mistake_inputs
    )
    encoder_seconds = perf_counter() - started

    decoder_step_ids = prompt_ids
    full_attention_mask = prompt_mask
    past_key_values = None
    unfinished = torch.ones(batch_size, dtype=torch.bool, device=device)
    generated: list[torch.Tensor] = []
    first_token_seconds: float | None = None

    for step in range(int(max_length)):
        decoder_outputs = model.decoder(
            input_ids=decoder_step_ids,
            attention_mask=full_attention_mask,
            encoder_hidden_states=encoder_hidden_states,
            past_key_values=past_key_values,
            use_cache=True,
            return_dict=True,
            # The upstream decoder constructs a square bidirectional mask for
            # the prompt. Once KV cache is populated the query has length one,
            # so that square mask must not be applied again.
            initial_prompt_lengths=(
                initial_prompt_lengths if past_key_values is None else [0] * batch_size
            ),
        )
        logits = model.lm_head(decoder_outputs[0])[:, -1, :]
        next_tokens = torch.argmax(logits, dim=-1)
        next_tokens = torch.where(
            unfinished, next_tokens, torch.full_like(next_tokens, pad_token_id)
        )
        generated.append(next_tokens)
        if first_token_seconds is None:
            first_token_seconds = perf_counter() - started
        if on_token is not None:
            on_token(next_tokens.detach(), step, perf_counter() - started)

        unfinished &= next_tokens != eos_token_id
        if not bool(unfinished.any()):
            break
        past_key_values = decoder_outputs.past_key_values
        if past_key_values is None:
            raise RuntimeError("LadderSym decoder did not return KV cache")
        decoder_step_ids = next_tokens.unsqueeze(1)
        full_attention_mask = torch.cat(
            [full_attention_mask, (next_tokens != pad_token_id).long().unsqueeze(1)], dim=1
        )

    decoded = (
        torch.stack(generated, dim=1)
        if generated
        else torch.empty((batch_size, 0), dtype=torch.long, device=device)
    )
    model._laddersym_stream_metrics = {
        "encoder_seconds": round(encoder_seconds, 6),
        "first_token_seconds": round(first_token_seconds or 0.0, 6),
        "decode_seconds": round(perf_counter() - started, 6),
        "generated_tokens": int(decoded.shape[1]),
    }
    # Upstream inference removes this leading item after decoding. Its value
    # is not consumed, but retaining it keeps the native result contract.
    return torch.cat([prompt_ids[:, -1:], decoded], dim=1)


def install_cached_streaming_decoder(model: Any) -> None:
    """Replace only this model instance's slow generator with the cached one."""

    if getattr(model, "_laddersym_streaming_decoder_installed", False):
        return

    def generate(*args: Any, **kwargs: Any) -> torch.Tensor:
        return cached_greedy_generate(model, *args, **kwargs)

    model.generate = generate
    model._laddersym_streaming_decoder_installed = True
