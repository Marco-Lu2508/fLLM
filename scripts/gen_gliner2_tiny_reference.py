"""Per-stage reference numbers for the tiny checkpoints, from the Python package.
Needs the gliner2 Python package on PYTHONPATH. Uses the exact extract() preprocessing path (Schema.from_dict + collator)."""
import json, os
import torch
torch.set_num_threads(4)
from gliner2 import GLiNER2
from gliner2.inference.schema import Schema

def r6(x):
    return [round(float(v), 6) for v in torch.as_tensor(x).flatten().tolist()]

def stages(variant):
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "rust", "engine", "testdata", variant)
    model = GLiNER2.from_pretrained(path); model.eval()
    text = "Alice Smith works for Acme Corp."
    schema = {"entities": {"person": "a person's full name", "organization": "a company or organization name"}}
    sch = Schema.from_dict(schema)
    schema_dicts, _meta = model._build_schema_dicts_and_metadata([sch])
    model.processor.change_mode(is_training=False)
    batch = model.processor.collate_fn_inference([(text, schema_dicts[0])])
    ids = batch.input_ids[0, :batch.original_lengths[0]].tolist()
    pos = list(batch.schema_special_indices[0][0])
    text_first = batch.text_word_indices[0, :batch.text_word_counts[0]].tolist()
    with torch.inference_mode():
        hidden = model.encoder(input_ids=torch.tensor([ids]), attention_mask=torch.ones(1, len(ids), dtype=torch.long)).last_hidden_state[0]
        field_embs = hidden[pos[1:]]
        queries = model.count_embed(field_embs, 2)
        token_embs = hidden[text_first]
        flat_q = queries.reshape(-1, queries.shape[-1])
        span_logits = model.span_rep.score_queries(token_embs.unsqueeze(0), flat_q.unsqueeze(0), mask_invalid=False)[0]
        count_logits = model.count_pred(hidden[pos[0]:pos[0]+1])[0]
    final = model.extract(text, sch, include_confidence=True, include_spans=True)
    text2 = "A large item in stock."
    schema2 = {"structures": {"item": {"fields": [{"name": "size", "dtype": "str", "choices": ["small", "large"]}, {"name": "name", "dtype": "str"}]}}}
    final2 = model.extract(text2, Schema.from_dict(schema2), include_confidence=True, include_spans=True)
    ref = {
        "variant": variant, "text": text, "schema": schema,
        "input_ids": [int(i) for i in ids],
        "hidden_first4": r6(hidden[:4]), "hidden_last4": r6(hidden[-4:]),
        "hidden_all": r6(hidden), "queries_all": r6(queries), "span_logits_all": r6(span_logits),
        "field_positions": [int(p) for p in pos],
        "count_logits": r6(count_logits), "count_argmax": int(count_logits.argmax()),
        "queries_first_q": r6(queries.reshape(-1, queries.shape[-1])[0]),
        "span_logits_first_q_first_span": r6(span_logits[0, 0]),
        "span_logits_max": round(float(span_logits.max()), 6),
        "final": final, "choice_text": text2, "choice_schema": schema2, "choice_final": final2,
    }
    json.dump(ref, open(f"{path}/reference.json", "w"), indent=1, default=str)
    print(variant, "ids", len(ids), "pos", pos, "argmax", ref["count_argmax"], "span_max", ref["span_logits_max"])
    print(" tokens:", batch.schema_tokens_list[0])

stages("gliner2_tiny_lstm")
stages("gliner2_tiny_v2")
