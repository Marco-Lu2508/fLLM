#!/usr/bin/env python3
"""Capacity calculator: users and tokens per day to cards needed, with the formula shown.

    python3 scenarios/capacity.py --users 400 --requests-per-user-day 60 \
        --input-tokens 2500 --output-tokens 250 --cards-per-node 8 \
        --prefill-tokens-per-second-per-card 45000 \
        --decode-tokens-per-second-per-card 9000

The formula, in two independent steps (the old version multiplied the whole day by
the peak factor and then called the result a peak hour; a peak hour and a workday
are different windows and are now computed separately):

    requests_per_day   = users * requests_per_user_day
    average_hour       = requests_per_day / workday_hours
    peak_hour          = average_hour * peak_factor
    peak_prompt_tokens = peak_hour * input_tokens
    peak_output_tokens = peak_hour * output_tokens
    busy_seconds_peak  = peak_prompt_tokens / prefill_tps_per_card
                       + peak_output_tokens / decode_tps_per_card    (on ONE card)
    cards_needed       = ceil(busy_seconds_peak / (3600 * target_utilization))

so the fleet is sized so the busiest hour fits at the target utilization, and the
day totals are printed beside it. Memory is part of the answer, not an afterthought:
weights + KV cache + activations must fit one card, or the card count is fiction:

    kv_bytes_per_token = 2 (K and V) * layers * kv_heads * head_dim * bytes_per_element
    kv_gib_per_sequence = kv_bytes_per_token * context_tokens / 2^30
    sequences_per_card = floor((card_memory_gib - weights_gib - activation_gib)
                               / kv_per_sequence_gib)
    cards_for_memory   = ceil(peak_concurrency / sequences_per_card)

and the answer is max(cards_needed, cards_for_memory).

Throughput and memory numbers are inputs, never constants of this script: measure
them on one node (`fllm-rs bench-serve`, docs/cluster.md) and pass them in. With no
--prefill/--decode rates the script says so and refuses to invent an answer.
"""
from __future__ import annotations

import argparse
import math
import sys


def compute(args: argparse.Namespace) -> dict:
    requests_per_day = args.users * args.requests_per_user_day
    average_hour = requests_per_day / max(args.workday_hours, 1e-9)
    peak_hour = average_hour * args.peak_factor
    peak_prompt = peak_hour * args.input_tokens
    peak_output = peak_hour * args.output_tokens
    out = {
        "requests_per_day": requests_per_day,
        "average_hour_requests": average_hour,
        "peak_hour_requests": peak_hour,
        "peak_prompt_tokens": peak_prompt,
        "peak_output_tokens": peak_output,
    }
    if args.prefill_tokens_per_second_per_card and args.decode_tokens_per_second_per_card:
        prefill_s = peak_prompt / args.prefill_tokens_per_second_per_card
        decode_s = peak_output / args.decode_tokens_per_second_per_card
        busy = prefill_s + decode_s
        cards = math.ceil(busy / (3600 * args.target_utilization))
        out.update({
            "prefill_seconds_on_one_card": prefill_s,
            "decode_seconds_on_one_card": decode_s,
            "busy_seconds_on_one_card": busy,
            "cards_for_throughput": cards,
        })
    if args.layers and args.kv_heads and args.head_dim and args.bytes_per_element:
        kv_bytes_per_token = 2 * args.layers * args.kv_heads * args.head_dim * args.bytes_per_element
        kv_gib_per_seq = kv_bytes_per_token * args.context_tokens / 2**30
        free_gib = args.card_memory_gib - args.weights_gib - args.activation_gib
        if free_gib <= 0:
            out["memory_error"] = "weights + activations already exceed one card's memory"
        elif kv_gib_per_seq <= 0:
            out["memory_error"] = "KV cache per sequence is zero (check the model shape)"
        else:
            seqs_per_card = math.floor(free_gib / kv_gib_per_seq)
            if seqs_per_card < 1:
                out["memory_error"] = "not even one sequence's KV cache fits beside the weights"
            else:
                out.update({
                    "kv_bytes_per_token": kv_bytes_per_token,
                    "kv_gib_per_sequence": kv_gib_per_seq,
                    "sequences_per_card": seqs_per_card,
                    "free_gib_per_card": free_gib,
                    "cards_for_memory": math.ceil(args.peak_concurrency / seqs_per_card),
                })
    cards = max(out.get("cards_for_throughput", 0), out.get("cards_for_memory", 0))
    out["cards_needed"] = cards
    out["nodes_needed"] = math.ceil(cards / max(args.cards_per_node, 1)) if cards else 0
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--users", type=int, default=400)
    parser.add_argument("--requests-per-user-day", type=float, default=60)
    parser.add_argument("--input-tokens", type=float, default=2500, help="mean prompt tokens per request")
    parser.add_argument("--output-tokens", type=float, default=250, help="mean generated tokens per request")
    parser.add_argument("--workday-hours", type=float, default=10)
    parser.add_argument("--peak-factor", type=float, default=3.0, help="busiest hour / average hour")
    parser.add_argument("--target-utilization", type=float, default=0.7)
    parser.add_argument("--cards-per-node", type=int, default=8)
    parser.add_argument("--peak-concurrency", type=float, default=64, help="sequences running at once in the peak hour")
    parser.add_argument("--prefill-tokens-per-second-per-card", type=float, default=0)
    parser.add_argument("--decode-tokens-per-second-per-card", type=float, default=0)
    parser.add_argument("--layers", type=int, default=0)
    parser.add_argument("--kv-heads", type=int, default=0)
    parser.add_argument("--head-dim", type=int, default=0)
    parser.add_argument("--bytes-per-element", type=float, default=0, help="KV dtype bytes (2 for fp16/bf16, 1 for fp8)")
    parser.add_argument("--context-tokens", type=float, default=8192)
    parser.add_argument("--weights-gib", type=float, default=0)
    parser.add_argument("--activation-gib", type=float, default=2.0)
    parser.add_argument("--card-memory-gib", type=float, default=0, help="usable memory of one card, e.g. 80 for an 80 GiB card minus driver/runtime")
    args = parser.parse_args()

    r = compute(args)
    print("fLLM capacity")
    print(f"  users                  {args.users} x {args.requests_per_user_day:g} requests/day")
    print(f"  requests per day       {r['requests_per_day']:,.0f}")
    print(f"  average hour           {r['average_hour_requests']:,.0f} requests")
    print(f"  peak hour (x{args.peak_factor:g})     {r['peak_hour_requests']:,.0f} requests")
    print(f"  peak prompt tokens     {r['peak_prompt_tokens']:,.0f} in that hour")
    print(f"  peak output tokens     {r['peak_output_tokens']:,.0f} in that hour")
    if "cards_for_throughput" in r:
        print(f"  work on one card       prefill {r['prefill_seconds_on_one_card']:,.0f}s + decode {r['decode_seconds_on_one_card']:,.0f}s = {r['busy_seconds_on_one_card']:,.0f}s in the peak hour")
        print(f"  cards for throughput   {r['cards_for_throughput']} (at {args.target_utilization:.0%} of one hour)")
    else:
        print("  cards for throughput   NOT computed: pass --prefill-tokens-per-second-per-card and")
        print("                         --decode-tokens-per-second-per-card measured on one node")
        print("                         (fllm-rs bench-serve); this script invents no rates")
    if "cards_for_memory" in r:
        print(f"  KV per token           {r['kv_bytes_per_token']:,} bytes; per sequence at {args.context_tokens:,.0f} tokens: {r['kv_gib_per_sequence']:.2f} GiB")
        print(f"  free per card          {r['free_gib_per_card']:.1f} GiB (card {args.card_memory_gib:g} - weights {args.weights_gib:g} - activations {args.activation_gib:g})")
        print(f"  sequences per card     {r['sequences_per_card']} for {args.peak_concurrency:g} concurrent")
        print(f"  cards for memory       {r['cards_for_memory']}")
    elif "memory_error" in r:
        print(f"  memory                 ERROR: {r['memory_error']}")
    else:
        print("  memory                 NOT computed: pass --layers --kv-heads --head-dim")
        print("                         --bytes-per-element --weights-gib --card-memory-gib")
    if r['cards_needed']:
        print(f"  cards needed           {r['cards_needed']}")
        print(f"  nodes of {args.cards_per_node}    {r['nodes_needed']}")
    else:
        print("  cards needed           NOT computed: no rate and no memory inputs were given,")
        print("                         so there is no answer yet (0 is not an answer)")
    print()
    print("formula: peak_hour = users*requests/day / workday_hours * peak_factor;")
    print("         cards = ceil((peak_prompt/prefill_tps + peak_output/decode_tps) / (3600 * target_utilization)),")
    print("         and at least ceil(peak_concurrency / sequences_per_card) from the memory side")
    return 0


if __name__ == "__main__":
    sys.exit(main())
