"""Build tiny GLiNER2 span checkpoints for both counting layers.

Needs the gliner2 Python package on PYTHONPATH. Then regenerate the
per-stage reference numbers with scripts/gen_gliner2_tiny_reference.py
and commit the fixtures with git add -f (codecs hide *.safetensors)."""
import json, os
import torch
torch.set_num_threads(4)
from safetensors.torch import save_file

BASE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "rust", "engine", "testdata")
H, INTER, HEADS, LAYERS, MAXW = 32, 64, 4, 2, 8

# Tiny WordLevel vocab: specials first (DeBERTa-ish ids don't matter, consistency does),
# then every word the tests use (lowercased word-splitter tokens + prompt pieces).
SPECIALS = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[SEP_STRUCT]", "[SEP_TEXT]", "[P]", "[C]", "[E]", "[R]", "[L]",
            "[EXAMPLE]", "[OUTPUT]", "[DESCRIPTION]", "(", ")", ",", "|", "."]
WORDS = ["alice", "smith", "works", "for", "acme", "corp", "the", "widget", "pro", "costs", "19", ".",
         "99", "dollars", "and", "is", "happy", "with", "it", "bob", "jones", "paris", "a", "large",
         "item", "in", "stock", "small", "red", "blue", "outdoor", "arrived", "person", "organization",
         "entities", "product", "size", "color", "name", "works_for", "sentiment", "positive", "negative",
         "item:", "(", ")", "hello", "world", "carol", "white", "met", "person's", "full", "company", "or", "person:", "organization:"]
vocab = {}
for t in SPECIALS + [w for w in WORDS if w not in SPECIALS]:
    if t not in vocab:
        vocab[t] = len(vocab)
VOCAB = len(vocab)
print("vocab", VOCAB)

def tokenizer_json(path):
    tok = {
        "version": "1.0",
        "truncation": None, "padding": None,
        "added_tokens": [
            {"id": vocab[s], "content": s, "single_word": False, "lstrip": False, "rstrip": False, "normalized": False, "special": s.startswith("[")}
            for s in SPECIALS if s.startswith("[")
        ],
        "normalizer": None,
        "pre_tokenizer": {"type": "Whitespace"},
        "post_processor": None,
        "decoder": None,
        "model": {"type": "WordLevel", "unk_token": "[UNK]", "vocab": vocab},
    }
    json.dump(tok, open(path, "w"), indent=1)

def enc_cfg():
    return {"hidden_size": H, "intermediate_size": INTER, "num_attention_heads": HEADS,
            "num_hidden_layers": LAYERS, "vocab_size": VOCAB, "max_position_embeddings": 512,
            "max_relative_positions": -1, "position_buckets": 256, "layer_norm_eps": 1e-7,
            "type_vocab_size": 0, "position_biased_input": False, "relative_attention": True,
            "share_att_key": True, "pos_att_type": ["p2c", "c2p"], "norm_rel_ebd": "layer_norm",
            "hidden_act": "gelu", "attention_probs_dropout_prob": 0.1, "hidden_dropout_prob": 0.1,
            "pad_token_id": 0, "pooler_hidden_act": "gelu", "pooler_hidden_size": H,
            "pooler_dropout": 0, "initializer_range": 0.02, "legacy": True, "model_type": "deberta-v2"}

def build_tensors(rng, counting):
    def lin(a, b, scale=0.05):
        return (torch.randn(a, b, generator=rng) * scale, torch.randn(a, generator=rng) * scale)
    def put(d, name, t):
        d[name] = t.float().contiguous()
    d = {}
    w, b = lin(VOCAB, H, 0.02); put(d, "encoder.embeddings.word_embeddings.weight", w)
    put(d, "encoder.embeddings.LayerNorm.weight", torch.ones(H)); put(d, "encoder.embeddings.LayerNorm.bias", torch.zeros(H))
    put(d, "encoder.encoder.LayerNorm.weight", torch.ones(H)); put(d, "encoder.encoder.LayerNorm.bias", torch.zeros(H))
    put(d, "encoder.encoder.rel_embeddings.weight", torch.randn(512, H, generator=rng) * 0.05)
    for i in range(LAYERS):
        p = f"encoder.encoder.layer.{i}"
        for nm in ("query_proj", "key_proj", "value_proj"):
            ww, bb = lin(H, H); put(d, f"{p}.attention.self.{nm}.weight", ww); put(d, f"{p}.attention.self.{nm}.bias", bb)
        ww, bb = lin(H, H); put(d, f"{p}.attention.output.dense.weight", ww); put(d, f"{p}.attention.output.dense.bias", bb)
        put(d, f"{p}.attention.output.LayerNorm.weight", torch.ones(H)); put(d, f"{p}.attention.output.LayerNorm.bias", torch.zeros(H))
        ww, bb = lin(INTER, H); put(d, f"{p}.intermediate.dense.weight", ww); put(d, f"{p}.intermediate.dense.bias", bb)
        ww, bb = lin(H, INTER); put(d, f"{p}.output.dense.weight", ww); put(d, f"{p}.output.dense.bias", bb)
        put(d, f"{p}.output.LayerNorm.weight", torch.ones(H)); put(d, f"{p}.output.LayerNorm.bias", torch.zeros(H))
    for nm, inp in [("project_start", H), ("project_end", H), ("out_project", 2 * H)]:
        ww, bb = lin(4 * H, inp); put(d, f"span_rep.span_rep_layer.{nm}.0.weight", ww); put(d, f"span_rep.span_rep_layer.{nm}.0.bias", bb)
        ww, bb = lin(H, 4 * H); put(d, f"span_rep.span_rep_layer.{nm}.3.weight", ww); put(d, f"span_rep.span_rep_layer.{nm}.3.bias", bb)
    for nm, outd in [("classifier", 1), ("count_pred", 20)]:
        ww, bb = lin(2 * H, H); put(d, f"{nm}.0.weight", ww); put(d, f"{nm}.0.bias", bb)
        ww, bb = lin(outd, 2 * H); put(d, f"{nm}.2.weight", ww); put(d, f"{nm}.2.bias", bb)
    # counting layer
    put(d, "count_embed.pos_embedding.weight", torch.randn(20, H, generator=rng) * 0.05)
    ww, bb = lin(3 * H, H); put(d, "count_embed.gru.weight_ih_l0", ww); put(d, "count_embed.gru.bias_ih_l0", bb)
    ww, bb = lin(3 * H, H); put(d, "count_embed.gru.weight_hh_l0", ww); put(d, "count_embed.gru.bias_hh_l0", bb)
    if counting == "count_lstm":
        ww, bb = lin(4 * H, 2 * H); put(d, "count_embed.projector.0.weight", ww); put(d, "count_embed.projector.0.bias", bb)
        ww, bb = lin(H, 4 * H); put(d, "count_embed.projector.2.weight", ww); put(d, "count_embed.projector.2.bias", bb)
    else:  # count_lstm_v2: DownscaledTransformer(input=H, hidden=128) -- but our H=32; package hardcodes 128! layers.py DownscaledTransformer(hidden_size=128). d_model=128 regardless of H.
        D2 = 128
        ww, bb = lin(D2, H); put(d, "count_embed.transformer.in_projector.weight", ww); put(d, "count_embed.transformer.in_projector.bias", bb)
        for li in range(2):
            p = f"count_embed.transformer.transformer.layers.{li}"
            ww, bb = lin(3 * D2, D2); put(d, f"{p}.self_attn.in_proj_weight", ww); put(d, f"{p}.self_attn.in_proj_bias", bb)
            ww, bb = lin(D2, D2); put(d, f"{p}.self_attn.out_proj.weight", ww); put(d, f"{p}.self_attn.out_proj.bias", bb)
            ww, bb = lin(2 * D2, D2); put(d, f"{p}.linear1.weight", ww); put(d, f"{p}.linear1.bias", bb)
            ww, bb = lin(D2, 2 * D2); put(d, f"{p}.linear2.weight", ww); put(d, f"{p}.linear2.bias", bb)
            put(d, f"{p}.norm1.weight", torch.ones(D2)); put(d, f"{p}.norm1.bias", torch.zeros(D2))
            put(d, f"{p}.norm2.weight", torch.ones(D2)); put(d, f"{p}.norm2.bias", torch.zeros(D2))
        ww, bb = lin(H, D2 + H); put(d, "count_embed.transformer.out_projector.0.weight", ww); put(d, "count_embed.transformer.out_projector.0.bias", bb)
        ww, bb = lin(H, H); put(d, "count_embed.transformer.out_projector.2.weight", ww); put(d, "count_embed.transformer.out_projector.2.bias", bb)
        ww, bb = lin(H, H); put(d, "count_embed.transformer.out_projector.4.weight", ww); put(d, "count_embed.transformer.out_projector.4.bias", bb)
    return d

def write_variant(name, counting, seed):
    out = f"{BASE}/{name}"
    os.makedirs(out + "/encoder_config", exist_ok=True)
    rng = torch.Generator().manual_seed(seed)
    d = build_tensors(rng, counting)
    save_file(d, out + "/model.safetensors", metadata={"format": "pt"})
    json.dump(enc_cfg(), open(out + "/encoder_config/config.json", "w"), indent=1)
    json.dump({"model_type": "extractor", "counting_layer": counting, "max_width": MAXW,
               "model_name": "tiny", "token_pooling": "first"}, open(out + "/config.json", "w"), indent=1)
    tokenizer_json(out + "/tokenizer.json")
    print("wrote", out, os.path.getsize(out + "/model.safetensors"), "bytes")

write_variant("gliner2_tiny_lstm", "count_lstm", 1234)
write_variant("gliner2_tiny_v2", "count_lstm_v2", 5678)
