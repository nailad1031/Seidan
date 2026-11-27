"""GLM-5.3-Flash portable GGUF reference pack builder. Never copies tensor payloads.

Only GGUF headers are read; tensor payloads remain references into the GGUF shards.
By default, shard paths are stored relative to the pack directory (e.g.
``../../models/GLM-5.3-Flash/UD-IQ2_XXS/GLM-5.3-Flash-UD-IQ2_XXS-00001-of-00004.gguf``) so the
entire release folder can be moved to another drive or another PC without rebuilding.
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
import os
import pathlib
import random
import re

from gguf_reader import BLOCK_GEOMETRY, GGUFFile

ROOT = pathlib.Path(__file__).resolve().parents[1]
DEFAULT_SOURCE = ROOT / "models" / "GLM-5.3-Flash" / "UD-IQ2_XXS"
DEFAULT_OUT = ROOT / "packs" / "glm53-iq2xxs"
EXPERT = re.compile(r"blk\.(\d+)\.ffn_(gate|up|down)_exps\.weight\Z")
GLM4_PATTERN = (
    r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])"
    r"|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*"
    r"|\s*[\r\n]+|\s+(?!\S)|\s+"
)
EOG_TEXT = {
    "<|eot_id|>", "<|im_end|>", "<|end|>", "<|return|>", "<|call|>", "<|flush|>",
    "<|calls|>", "<end_of_turn>", "<|endoftext|>", "</s>", "<|eom_id|>", "<EOT>",
    "_<EOT>", "[EOT]", "[EOS]", "<|end_of_text|>", "<end_of_utterance>", "<eos>",
    "<turn|>", "<|tool_response>", "<｜end▁of▁sentence｜>", "[e~[",
}


def write_json(path: pathlib.Path, obj) -> None:
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def tensor_bytes(t) -> int:
    if not 1 <= len(t.shape) <= 4 or any(d <= 0 for d in t.shape):
        raise ValueError(f"invalid dimensions: {t.name}: {t.shape}")
    geom = BLOCK_GEOMETRY.get(t.type_name)
    if geom is None or t.shape[0] % geom[0]:
        raise ValueError(f"unsupported type or nonintegral quantized row: {t.name}: {t.type_name}")
    n = t.expected_bytes()
    if n is None:
        raise ValueError(f"cannot calculate payload bytes: {t.name}")
    return n


def format_shard_path(shard_path: pathlib.Path, out_dir: pathlib.Path, relative: bool) -> str:
    resolved_shard = shard_path.resolve()
    if relative:
        try:
            rel = os.path.relpath(resolved_shard, out_dir.resolve())
            return rel.replace("\\", "/")
        except ValueError:
            # Different drive on Windows: fall back to forward-slash absolute path
            pass
    return str(resolved_shard).replace("\\", "/")


def pack(source: pathlib.Path, out: pathlib.Path, *, relative: bool = True):
    paths = sorted(source.glob("*.gguf")) if source.is_dir() else sorted(source.parent.glob(source.name))
    if not paths:
        raise ValueError(f"no GGUF shards: {source}")
    gs = [GGUFFile(p) for p in paths]
    md = gs[0].metadata
    arch = md.get("general.architecture")
    if arch not in ("glm5next", "glm5-next"):
        raise ValueError(f"unsupported architecture: {arch}")
    hp = {k[len(arch) + 1:].replace(".", "_"): v for k, v in md.items() if k.startswith(arch + ".")}
    n = hp["block_count"]
    hp.setdefault("nextn_predict_layers", 0)
    if hp["nextn_predict_layers"] not in (0, 1) or n - hp["nextn_predict_layers"] != 45:
        raise ValueError("expected 45 main blocks and optional one NextN")
    if hp["leading_dense_block_count"] != 3 or hp["expert_count"] != 288:
        raise ValueError("expected 3 leading dense blocks and 288 routed experts")
    hp.setdefault("expert_shared_feed_forward_length", hp["expert_feed_forward_length"] * hp["expert_shared_count"])
    hp.setdefault("attention_indexer_kpool_select_tail", True)
    hp.setdefault("attention_indexer_index_share_mtp", False)
    hp.setdefault("attention_indexer_types", [True] * n)
    hp["main_block_count"] = n - hp["nextn_predict_layers"]
    for key in ("attention_head_count_kv", "swiglu_clamp_exp", "swiglu_clamp_shexp", "attention_indexer_types"):
        if len(hp[key]) != n:
            raise ValueError(f"{key}: expected {n} entries")
    if not all(v is True for v in hp["attention_indexer_types"]):
        raise ValueError("this pack format currently requires full indexer types")
    layers = []
    for il in range(n):
        kv = hp["attention_head_count_kv"][il]
        if kv not in (0, 1):
            raise ValueError(f"unsupported head_count_kv in layer {il}: {kv}")
        nextn = il >= hp["main_block_count"]
        layers.append(dict(layer=il, attention="MLA+DSA" if kv else "KDA",
                           ffn="dense-FFN" if il < hp["leading_dense_block_count"] else "MoE",
                           nextn=nextn, hyper_connection=not nextn))
    out.mkdir(parents=True, exist_ok=True)
    tensors, experts, shards, seen = [], [], [], set()
    classes = collections.Counter()
    type_bytes = collections.Counter()
    for si, g in enumerate(gs):
        size = g.path.stat().st_size
        if g.metadata.get("split.count", 1) != len(gs) or g.metadata.get("split.no", 0) != si:
            raise ValueError(f"missing or unordered shards: {g.path}")
        if g.metadata.get("split.tensors.count", sum(len(x.tensors) for x in gs)) != sum(len(x.tensors) for x in gs):
            raise ValueError(f"split tensor count mismatch: {g.path}")
        for k, v in g.metadata.items():
            if k.startswith((arch + ".", "tokenizer.")) and k in md and md[k] != v:
                raise ValueError(f"conflicting shard metadata: {g.path.name}: {k}")
        shards.append(dict(
            name=g.path.name,
            path=format_shard_path(g.path, out, relative),
            bytes=size,
            data_start=g.data_start,
            alignment=g.alignment,
            tensor_count=len(g.tensors),
        ))
        end = g.data_start
        for t in sorted(g.tensors, key=lambda t: t.offset):
            if t.name in seen:
                raise ValueError(f"duplicate tensor: {t.name}")
            seen.add(t.name)
            nb = tensor_bytes(t)
            off = g.data_start + t.offset
            if off != (end + g.alignment - 1) // g.alignment * g.alignment or off + nb > size:
                raise ValueError(f"nonconsecutive/out-of-file payload: {g.path.name}: {t.name}")
            end = off + nb
            dims = t.shape + [1] * (4 - len(t.shape))
            tensors.append([t.name, t.type_id, t.type_name, *dims, g.path.name, off, nb, len(t.shape)])
            match = EXPERT.fullmatch(t.name)
            if match:
                il, role = int(match[1]), match[2]
                if il >= n or layers[il]["ffn"] != "MoE":
                    raise ValueError(f"expert on invalid layer: {t.name}")
                want = [hp["expert_feed_forward_length"], hp["embedding_length"]] if role == "down" else [hp["embedding_length"], hp["expert_feed_forward_length"]]
                if t.shape != want + [hp["expert_count"]]:
                    raise ValueError(f"expert shape: {t.name}: {t.shape}")
                be, bb = BLOCK_GEOMETRY[t.type_name]
                slice_bytes = t.shape[0] // be * bb * t.shape[1]
                if slice_bytes * hp["expert_count"] != nb:
                    raise ValueError(f"slice byte count: {t.name}")
                previous_end = off
                for e in range(hp["expert_count"]):
                    begin = off + e * slice_bytes
                    if begin != previous_end or begin + slice_bytes > end:
                        raise ValueError(f"noncontiguous/out-of-range slice: {t.name}")
                    previous_end = begin + slice_bytes
                experts.append([il, role, t.type_id, g.path.name, off, slice_bytes, hp["expert_count"]])
                classes["nextn_routed" if layers[il]["nextn"] else "main_routed"] += nb
            else:
                il_match = re.match(r"blk\.(\d+)\.", t.name)
                cls = "global_non_routed" if not il_match else ("nextn_non_routed" if int(il_match[1]) >= hp["main_block_count"] else "main_non_routed")
                classes[cls] += nb
            type_bytes[t.type_name] += nb
        if end != size:
            raise ValueError(f"trailing or truncated shard: {g.path.name}: {end} != {size}")
    if len(experts) != 3 * (n - hp["leading_dense_block_count"]):
        raise ValueError("missing expert roles")
    tokens = md["tokenizer.ggml.tokens"]
    merges = md["tokenizer.ggml.merges"]
    token_types = md["tokenizer.ggml.token_type"]
    if len(tokens) != hp["vocab_size"] or len(token_types) != len(tokens):
        raise ValueError("tokenizer vocabulary/type count mismatch")
    special = {k.removeprefix("tokenizer.ggml."): v for k, v in md.items()
               if k.startswith("tokenizer.ggml.") and k.endswith("_token_id")}
    if any(not isinstance(v, int) or not 0 <= v < len(tokens) for v in special.values()):
        raise ValueError("invalid special token ID")
    eog = {i for i, token in enumerate(tokens) if token in EOG_TEXT}
    eog.update(v for k, v in special.items() if k in ("eos_token_id", "eot_token_id", "eom_token_id", "fim_pad_token_id", "fim_rep_token_id", "fim_sep_token_id"))
    if ("<|return|>" in tokens and "<|call|>" in tokens) or ("<|calls|>" in tokens and "<|flush|>" in tokens):
        eog.difference_update(i for i, t in enumerate(tokens) if t == "<|end|>")
    tokenizer = dict(
        model=md["tokenizer.ggml.model"],
        pre=md["tokenizer.ggml.pre"],
        vocab_size=len(tokens),
        n_merges=len(merges),
        special_ids=special,
        eog_ids=sorted(eog),
        special_tokens={k: tokens[v] for k, v in special.items()},
        add_bos_token=md.get("tokenizer.ggml.add_bos_token", False),
        add_eos_token=md.get("tokenizer.ggml.add_eos_token", False),
        pre_pattern=GLM4_PATTERN if md["tokenizer.ggml.pre"] == "glm4" else None,
        pre_pattern_source="llama.cpp CHATGLM4 pre-tokenizer pattern",
        export_note="Portable GLM-5.3-Flash BPE metadata exported losslessly.",
    )
    rng = random.Random(530)
    probes = []
    for row in [rng.choice([r for r in experts if r[1] == role]) for role in ("gate", "up", "down")]:
        il, role, ty, shard, off, sb, ne = row
        e = rng.randrange(ne)
        probes.append(dict(name=f"blk.{il}.ffn_{role}_exps.weight", expert=e, shard=shard, offset=off + e * sb, bytes=sb))
    for row in rng.sample([t for t in tensors if not EXPERT.fullmatch(t[0])], 3):
        probes.append(dict(name=row[0], expert=-1, shard=row[7], offset=row[8], bytes=row[9]))
    for file, header, rows in (
        ("glm_tensors.tsv", ["name", "type", "type_name", "ne0", "ne1", "ne2", "ne3", "shard", "offset", "bytes", "n_dims"], tensors),
        ("glm_experts.tsv", ["layer", "role", "type", "shard", "offset", "slice_bytes", "n_expert"], sorted(experts)),
    ):
        with (out / file).open("w", encoding="utf-8", newline="") as f:
            w = csv.writer(f, delimiter="\t", lineterminator="\n")
            w.writerow(header)
            w.writerows(rows)
    model = dict(
        format="strata-glm-gguf-reference",
        version=1,
        architecture=arch,
        hparams=hp,
        layers=layers,
        shards=shards,
        tensor_count=len(tensors),
        expert_role_count=len(experts),
        tokenizer=tokenizer,
        chat_template=md.get("tokenizer.chat_template", ""),
        gguf_hparams={k: v for k, v in md.items() if k.startswith(arch + ".")},
        bytes_by_class=dict(classes),
        offset_probes=probes,
        probe_seed=530,
    )
    write_json(out / "glm_model.json", model)
    td = out / "tokenizer"
    td.mkdir(exist_ok=True)
    write_json(td / "tokens.json", tokens)
    write_json(td / "merges.json", merges)
    write_json(td / "token_type.json", token_types)
    write_json(td / "tokenizer.json", tokenizer)
    (td / "chat_template.jinja").write_text(model["chat_template"], encoding="utf-8", newline="\n")
    print(f"[pack] OK: {out} ({len(shards)} shards, {len(tensors)} tensors, {len(experts)} expert roles, relative={relative})")
    return model


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", type=pathlib.Path, default=DEFAULT_SOURCE, help="directory or wildcard covering ALL shards")
    ap.add_argument("--out", type=pathlib.Path, default=DEFAULT_OUT)
    ap.add_argument("--absolute", action="store_true", help="store absolute shard paths instead of relative paths")
    args = ap.parse_args()
    pack(args.source, args.out, relative=not args.absolute)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
