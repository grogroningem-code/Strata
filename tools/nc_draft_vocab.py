#!/usr/bin/env python3
"""Build reduced-vocabulary MTP draft head token lists for Strata's NemoChonk engine.

Output format: flat array of little-endian int32 token IDs (same as rt/draft_vocab.bin),
loaded by `strata-nemochonk --mtp-draft-vocab FILE`.

Sources supported (either or both):
  1. Model-generated token IDs: drives `strata-nemochonk --serve` over a JSONL prompt file
     (e.g. tools/nc_draft_vocab_prompts.jsonl) and counts every token ID the model emits.
  2. Plain UTF-8 public text files/directories: tokenizes with Tekken v15 (matching
     engine/src/nemochonk/nc_tekken.hpp) and counts token IDs.

For each requested size N (default: 16384, 32768, 65536), always includes every
control/special token and every single-byte token, fills the rest by descending count,
writes `<out-prefix>_<N>.bin`, and prints the share of counted occurrences covered.
"""

from __future__ import annotations

import argparse
import base64
import collections
import json
import os
import re
import struct
import subprocess
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

# Tekken v15 special token IDs (must match engine/src/nemochonk/nc_tekken.hpp)
ID_UNK = 0
ID_BOS = 1
ID_EOS = 2
ID_INST = 3
ID_INST_END = 4
ID_AVAIL_TOOLS = 5
ID_AVAIL_TOOLS_END = 6
ID_TOOL_RESULTS = 7
ID_TOOL_RESULTS_END = 8
ID_TOOL_CALLS = 9
ID_SYS = 17
ID_SYS_END = 18
ID_ARGS = 32
ID_THINK = 34
ID_THINK_END = 35
ID_SETTINGS = 36
ID_SETTINGS_END = 37


def _gpt2_unicode_to_byte() -> Dict[str, int]:
    """Inverse of GPT-2 / llama.cpp GGUF byte-level BPE unicode table."""
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("\xa1"), ord("\xac") + 1))
        + list(range(ord("\xae"), ord("\xff") + 1))
    )
    cs = list(bs)
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


_GPT2_U2B = _gpt2_unicode_to_byte()


def _decode_gpt2_token(s: str) -> Optional[bytes]:
    out = bytearray()
    for ch in s:
        b = _GPT2_U2B.get(ch)
        if b is None:
            return None
        out.append(b)
    return bytes(out)


# GGUF scalar types
_GGUF_TYPE_SIZES = {
    0: 1,   # UINT8
    1: 1,   # INT8
    2: 2,   # UINT16
    3: 2,   # INT16
    4: 4,   # UINT32
    5: 4,   # INT32
    6: 4,   # FLOAT32
    7: 1,   # BOOL
    10: 8,  # UINT64
    11: 8,  # INT64
    12: 8,  # FLOAT64
}


def _read_gguf_tokenizer_meta(gguf_path: Path) -> Tuple[List[str], Optional[List[int]]]:
    """Read only tokenizer.ggml.tokens and tokenizer.ggml.token_type from a GGUF header."""
    tokens: Optional[List[str]] = None
    token_types: Optional[List[int]] = None

    with gguf_path.open("rb") as f:
        magic = f.read(4)
        if magic != b"GGUF":
            raise ValueError(f"Not a GGUF file: {gguf_path}")
        version, _n_tensors, n_kv = struct.unpack("<IQQ", f.read(20))
        if version < 2 or version > 3:
            raise ValueError(f"Unsupported GGUF version {version} in {gguf_path}")

        def read_str() -> str:
            (slen,) = struct.unpack("<Q", f.read(8))
            return f.read(slen).decode("utf-8", errors="replace")

        def skip_str() -> None:
            (slen,) = struct.unpack("<Q", f.read(8))
            f.seek(slen, os.SEEK_CUR)

        def skip_val(vtype: int) -> None:
            if vtype == 8:  # STRING
                skip_str()
            elif vtype == 9:  # ARRAY
                elem_type, count = struct.unpack("<IQ", f.read(12))
                if elem_type in _GGUF_TYPE_SIZES:
                    f.seek(_GGUF_TYPE_SIZES[elem_type] * count, os.SEEK_CUR)
                elif elem_type == 8:
                    for _ in range(count):
                        skip_str()
                else:
                    for _ in range(count):
                        skip_val(elem_type)
            elif vtype in _GGUF_TYPE_SIZES:
                f.seek(_GGUF_TYPE_SIZES[vtype], os.SEEK_CUR)
            else:
                raise ValueError(f"Unknown GGUF value type {vtype}")

        for _ in range(n_kv):
            key = read_str()
            (vtype,) = struct.unpack("<I", f.read(4))
            if key == "tokenizer.ggml.tokens" and vtype == 9:
                elem_type, count = struct.unpack("<IQ", f.read(12))
                if elem_type != 8:
                    raise ValueError(f"Unexpected tokenizer.ggml.tokens elem_type {elem_type}")
                tokens = [read_str() for _ in range(count)]
            elif key == "tokenizer.ggml.token_type" and vtype == 9:
                elem_type, count = struct.unpack("<IQ", f.read(12))
                if elem_type == 5:  # INT32
                    raw = f.read(4 * count)
                    token_types = list(struct.unpack(f"<{count}i", raw))
                elif elem_type == 4:  # UINT32
                    raw = f.read(4 * count)
                    token_types = list(struct.unpack(f"<{count}I", raw))
                else:
                    for _ in range(count):
                        skip_val(elem_type)
            else:
                skip_val(vtype)
            if tokens is not None and token_types is not None:
                break

    if tokens is None:
        raise ValueError(f"tokenizer.ggml.tokens not found in {gguf_path}")
    return tokens, token_types


# Piece splitter matching Tekken v15 (words, contractions, numbers, punctuation, whitespace)
_PIECE_RE = re.compile(
    r"""[^\r\nA-Za-z0-9\u00C0-\u024F\u0400-\u04FF]?[A-Za-z\u00C0-\u024F\u0400-\u04FF]+|[0-9]{1,3}| ?[^\sA-Za-z0-9\u00C0-\u024F\u0400-\u04FF]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"""
)


class TekkenV15Tokenizer:
    """Standalone Tekken v15 BPE tokenizer matching engine/src/nemochonk/nc_tekken.hpp."""

    def __init__(self) -> None:
        self.vocab_size: int = 262144
        self.num_special_tokens: int = 1000
        self.bytes_to_rank: Dict[bytes, int] = {}
        self.special_ids: Set[int] = set()
        self.single_byte_ids: Set[int] = set()

    @classmethod
    def load(cls, path: Path) -> "TekkenV15Tokenizer":
        if path.is_dir():
            cand = path / "tekken.json"
            if cand.is_file():
                return cls.load_tekken_json(cand)
            ggufs = sorted(path.glob("*.gguf"))
            if ggufs:
                return cls.load_gguf(ggufs[0])
            raise FileNotFoundError(f"No tekken.json or .gguf found in {path}")
        if path.suffix.lower() == ".json":
            return cls.load_tekken_json(path)
        return cls.load_gguf(path)

    @classmethod
    def load_tekken_json(cls, path: Path) -> "TekkenV15Tokenizer":
        tok = cls()
        data = json.loads(path.read_text(encoding="utf-8"))
        cfg = data.get("config", {})
        tok.vocab_size = int(cfg.get("default_vocab_size", 262144))
        tok.num_special_tokens = min(int(cfg.get("default_num_special_tokens", 1000)), tok.vocab_size)
        tok.special_ids = set(range(tok.num_special_tokens))
        for sp in data.get("special_tokens", []):
            r = int(sp.get("rank", -1))
            if 0 <= r < tok.vocab_size:
                tok.special_ids.add(r)
        for entry in data.get("vocab", []):
            rank = int(entry["rank"])
            tid = tok.num_special_tokens + rank
            if tid >= tok.vocab_size:
                continue
            raw = base64.b64decode(entry["token_bytes"])
            if raw not in tok.bytes_to_rank:
                tok.bytes_to_rank[raw] = rank
            if len(raw) == 1:
                tok.single_byte_ids.add(tid)
        return tok

    @classmethod
    def load_gguf(cls, path: Path) -> "TekkenV15Tokenizer":
        tok = cls()
        tokens, token_types = _read_gguf_tokenizer_meta(path)
        tok.vocab_size = len(tokens)
        n_spec = 0
        if token_types is not None and len(token_types) == len(tokens):
            while n_spec < len(token_types) and token_types[n_spec] == 3:
                n_spec += 1
        if n_spec == 0:
            n_spec = min(1000, tok.vocab_size)
        tok.num_special_tokens = n_spec
        tok.special_ids = set(range(n_spec))
        for tid, s in enumerate(tokens):
            is_ctrl = (tid < n_spec) or (
                token_types is not None and tid < len(token_types) and token_types[tid] == 3
            )
            if is_ctrl:
                tok.special_ids.add(tid)
                continue
            raw = _decode_gpt2_token(s)
            if raw is None:
                raw = s.encode("utf-8")
            rank = tid - n_spec
            if raw not in tok.bytes_to_rank:
                tok.bytes_to_rank[raw] = rank
            if len(raw) == 1:
                tok.single_byte_ids.add(tid)
        return tok

    def mandatory_ids(self) -> Set[int]:
        """Every control/special token and every single-byte token."""
        return set(self.special_ids) | set(self.single_byte_ids)

    def _bpe_encode_piece(self, piece_bytes: bytes, out: List[int]) -> None:
        if not piece_bytes:
            return
        direct = self.bytes_to_rank.get(piece_bytes)
        if direct is not None:
            out.append(self.num_special_tokens + direct)
            return
        parts = [bytes([b]) for b in piece_bytes]
        b2r = self.bytes_to_rank
        while len(parts) > 1:
            best_rank = 1 << 30
            best_idx = -1
            for i in range(len(parts) - 1):
                r = b2r.get(parts[i] + parts[i + 1])
                if r is not None and r < best_rank:
                    best_rank = r
                    best_idx = i
            if best_idx < 0:
                break
            parts[best_idx] = parts[best_idx] + parts[best_idx + 1]
            del parts[best_idx + 1]
        for p in parts:
            r = b2r.get(p)
            if r is not None:
                out.append(self.num_special_tokens + r)
            else:
                for b in p:
                    rb = b2r.get(bytes([b]))
                    out.append(self.num_special_tokens + rb if rb is not None else ID_UNK)

    def encode(self, text: str) -> List[int]:
        out: List[int] = []
        for m in _PIECE_RE.finditer(text):
            self._bpe_encode_piece(m.group(0).encode("utf-8"), out)
        return out

    def encode_chat(self, item: dict) -> List[int]:
        ids: List[int] = [ID_BOS]
        system = item.get("system")
        if system:
            ids.append(ID_SYS)
            ids.extend(self.encode(system))
            ids.append(ID_SYS_END)
        tools = item.get("tools")
        if tools:
            tools_str = tools if isinstance(tools, str) else json.dumps(tools, ensure_ascii=False)
            ids.append(ID_AVAIL_TOOLS)
            ids.extend(self.encode(tools_str))
            ids.append(ID_AVAIL_TOOLS_END)

        messages = item.get("messages")
        if messages:
            for msg in messages:
                role = msg.get("role", "user")
                content = msg.get("content", "")
                if role == "user":
                    ids.append(ID_INST)
                    ids.extend(self.encode(content))
                    ids.append(ID_INST_END)
                elif role == "assistant":
                    if content:
                        ids.extend(self.encode(content))
                    ids.append(ID_EOS)
                elif role == "tool":
                    ids.append(ID_TOOL_RESULTS)
                    ids.extend(self.encode(content))
                    ids.append(ID_TOOL_RESULTS_END)
        else:
            prompt = item.get("prompt", "")
            ids.append(ID_INST)
            ids.extend(self.encode(prompt))
            ids.append(ID_INST_END)
        return ids


def collect_from_serve(
    serve_bin: str,
    model_path: str,
    prompts_path: Path,
    tok: TekkenV15Tokenizer,
    max_new: int,
    temperature: float,
    top_p: float,
    min_p: float,
    seed: int,
    engine_args: Sequence[str],
    limit: int = 0,
) -> collections.Counter:
    prompts: List[dict] = []
    with prompts_path.open("r", encoding="utf-8") as f:
        for ln in f:
            ln = ln.strip()
            if not ln or ln.startswith("#"):
                continue
            prompts.append(json.loads(ln))
    if limit > 0:
        prompts = prompts[:limit]

    cmd = [serve_bin, "--model", model_path, "--serve", *engine_args]
    sys.stderr.write(f"[nc_draft_vocab] launching: {' '.join(cmd)}\n")
    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=sys.stderr,
        text=True,
        bufsize=1,
    )
    assert proc.stdin is not None and proc.stdout is not None

    counts: collections.Counter = collections.Counter()
    failed = False
    try:
        while True:
            line = proc.stdout.readline()
            if not line:
                raise RuntimeError("strata-nemochonk --serve exited before READY")
            line = line.strip()
            if line.startswith("READY "):
                break

        for idx, item in enumerate(prompts, 1):
            p_ids = tok.encode_chat(item)
            csv_ids = ",".join(str(x) for x in p_ids)
            req_seed = seed + idx
            req = (
                f"GEN {max_new} temperature={temperature} top_p={top_p} "
                f"min_p={min_p} seed={req_seed} {csv_ids}\n"
            )
            proc.stdin.write(req)
            proc.stdin.flush()

            emitted = 0
            while True:
                line = proc.stdout.readline()
                if not line:
                    raise RuntimeError(f"strata-nemochonk --serve EOF on prompt {idx}/{len(prompts)}")
                line = line.strip()
                if line.startswith("T "):
                    tid = int(line[2:])
                    if 0 <= tid < tok.vocab_size:
                        counts[tid] += 1
                    emitted += 1
                elif line.startswith("DONE "):
                    break
                elif line.startswith("ERR "):
                    raise RuntimeError(f"strata-nemochonk --serve error on prompt {idx}: {line}")

            if idx % 20 == 0 or idx == len(prompts):
                sys.stderr.write(
                    f"[nc_draft_vocab] prompt {idx}/{len(prompts)}: +{emitted} tok "
                    f"(total={sum(counts.values())}, unique={len(counts)})\n"
                )
    except Exception:
        failed = True
        raise
    finally:
        try:
            proc.stdin.write("QUIT\n")
            proc.stdin.flush()
            proc.stdin.close()
        except OSError:
            pass
        rc = proc.wait(timeout=30)
        if not failed and rc != 0:
            raise RuntimeError(f"strata-nemochonk --serve exited with status {rc}")

    return counts


_TEXT_EXTS = {
    ".txt", ".md", ".rst", ".py", ".c", ".cc", ".cpp", ".cxx", ".h", ".hpp", ".cu", ".cuh",
    ".rs", ".go", ".js", ".ts", ".jsx", ".tsx", ".java", ".json", ".jsonl", ".yaml", ".yml",
    ".toml", ".sh", ".sql", ".html", ".css", ".csv",
}


def iter_corpus_files(paths: Sequence[str]) -> Iterable[Path]:
    for raw in paths:
        p = Path(raw)
        if p.is_file():
            yield p
        elif p.is_dir():
            for child in sorted(p.rglob("*")):
                if child.is_file() and child.suffix.lower() in _TEXT_EXTS:
                    yield child
        else:
            raise FileNotFoundError(f"Corpus path not found: {p}")


def collect_from_corpus(
    corpus_paths: Sequence[str],
    tok: TekkenV15Tokenizer,
    max_bytes: int = 0,
) -> collections.Counter:
    counts: collections.Counter = collections.Counter()
    bytes_read = 0
    files_done = 0
    for fpath in iter_corpus_files(corpus_paths):
        text = fpath.read_text(encoding="utf-8", errors="replace")
        if max_bytes > 0 and bytes_read + len(text.encode("utf-8")) > max_bytes:
            rem = max(0, max_bytes - bytes_read)
            text = text.encode("utf-8")[:rem].decode("utf-8", errors="ignore")
        ids = tok.encode(text)
        counts.update(t for t in ids if 0 <= t < tok.vocab_size)
        bytes_read += len(text.encode("utf-8"))
        files_done += 1
        if max_bytes > 0 and bytes_read >= max_bytes:
            break
    sys.stderr.write(
        f"[nc_draft_vocab] corpus: {files_done} file(s), {bytes_read / (1024 * 1024):.2f} MiB, "
        f"{sum(counts.values())} tokens ({len(counts)} unique)\n"
    )
    return counts


def build_shortlist(
    counts: collections.Counter,
    vocab_size: int,
    mandatory: Set[int],
    size: int,
) -> List[int]:
    mandatory_valid = sorted(t for t in mandatory if 0 <= t < vocab_size)
    if size < len(mandatory_valid):
        raise ValueError(
            f"Requested shortlist size {size} is smaller than mandatory token set ({len(mandatory_valid)})"
        )
    if size > vocab_size:
        raise ValueError(f"Requested shortlist size {size} exceeds vocab_size ({vocab_size})")

    mandatory_set = set(mandatory_valid)
    mandatory_sorted = sorted(mandatory_valid, key=lambda t: (-counts.get(t, 0), t))

    need = size - len(mandatory_sorted)
    nonzero_rest = [t for t in counts.keys() if 0 <= t < vocab_size and t not in mandatory_set]
    nonzero_rest.sort(key=lambda t: (-counts[t], t))

    selected = list(mandatory_sorted)
    if len(nonzero_rest) >= need:
        selected.extend(nonzero_rest[:need])
    else:
        selected.extend(nonzero_rest)
        used = set(selected)
        for tid in range(vocab_size):
            if len(selected) >= size:
                break
            if tid not in used:
                selected.append(tid)
                used.add(tid)

    assert len(selected) == size
    assert len(set(selected)) == size
    return selected


def write_draft_vocab_bin(path: Path, ids: Sequence[int]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        f.write(struct.pack(f"<{len(ids)}i", *ids))


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        description="Build NemoChonk MTP reduced-vocabulary draft head files (int32 LE)."
    )
    ap.add_argument(
        "--tokenizer",
        required=True,
        help="Path to tekken.json, model directory containing tekken.json, or main GGUF file.",
    )
    ap.add_argument(
        "--serve-bin",
        default="",
        help="Path to strata-nemochonk binary (enables model-generated token counting via --serve).",
    )
    ap.add_argument(
        "--model",
        default="",
        help="Model GGUF/dir passed to strata-nemochonk --model when --serve-bin is set.",
    )
    ap.add_argument(
        "--prompts",
        default="tools/nc_draft_vocab_prompts.jsonl",
        help="JSONL prompt file for --serve generation (default: tools/nc_draft_vocab_prompts.jsonl).",
    )
    ap.add_argument(
        "--max-new",
        type=int,
        default=192,
        help="Max generated tokens per prompt in --serve mode (default: 192).",
    )
    ap.add_argument("--temperature", type=float, default=0.0, help="Generation temperature (default: 0.0).")
    ap.add_argument("--top-p", type=float, default=1.0, help="Generation top-p (default: 1.0).")
    ap.add_argument("--min-p", type=float, default=0.005, help="Generation min-p (default: 0.005).")
    ap.add_argument("--seed", type=int, default=42, help="Base RNG seed (default: 42).")
    ap.add_argument(
        "--limit-prompts",
        type=int,
        default=0,
        help="Optional cap on number of prompts to run (0 = all).",
    )
    ap.add_argument(
        "--engine-arg",
        action="append",
        default=[],
        help="Extra argument passed to strata-nemochonk (repeatable, e.g. --engine-arg=--gpus --engine-arg=2).",
    )
    ap.add_argument(
        "--corpus",
        action="append",
        default=[],
        help="Plain UTF-8 public text file or directory to tokenize and count (repeatable).",
    )
    ap.add_argument(
        "--corpus-max-bytes",
        type=int,
        default=0,
        help="Optional cap on total UTF-8 bytes read from --corpus (0 = unlimited).",
    )
    ap.add_argument(
        "--load-counts",
        default="",
        help="Optional JSON file of previously saved token counts to merge.",
    )
    ap.add_argument(
        "--save-counts",
        default="",
        help="Optional JSON file path to save combined token counts for later reuse.",
    )
    ap.add_argument(
        "--sizes",
        default="16384,32768,65536",
        help="Comma-separated shortlist sizes to write (default: 16384,32768,65536).",
    )
    ap.add_argument(
        "--out-prefix",
        default="nc_draft_vocab",
        help="Output path prefix; writes <out-prefix>_<N>.bin (default: nc_draft_vocab).",
    )
    args = ap.parse_args(argv)

    tok = TekkenV15Tokenizer.load(Path(args.tokenizer))
    mandatory = tok.mandatory_ids()
    sys.stderr.write(
        f"[nc_draft_vocab] tokenizer loaded: vocab={tok.vocab_size}, "
        f"special={len(tok.special_ids)}, single_byte={len(tok.single_byte_ids)}, "
        f"mandatory={len(mandatory)}\n"
    )

    total_counts: collections.Counter = collections.Counter()
    gen_counts: collections.Counter = collections.Counter()
    corpus_counts: collections.Counter = collections.Counter()

    if args.load_counts:
        saved = json.loads(Path(args.load_counts).read_text(encoding="utf-8"))
        for k, v in saved.items():
            tid = int(k)
            if 0 <= tid < tok.vocab_size and int(v) > 0:
                total_counts[tid] += int(v)

    if args.serve_bin:
        if not args.model:
            ap.error("--model is required when --serve-bin is set")
        gen_counts = collect_from_serve(
            serve_bin=args.serve_bin,
            model_path=args.model,
            prompts_path=Path(args.prompts),
            tok=tok,
            max_new=args.max_new,
            temperature=args.temperature,
            top_p=args.top_p,
            min_p=args.min_p,
            seed=args.seed,
            engine_args=args.engine_arg,
            limit=args.limit_prompts,
        )
        total_counts.update(gen_counts)

    if args.corpus:
        corpus_counts = collect_from_corpus(args.corpus, tok, max_bytes=args.corpus_max_bytes)
        total_counts.update(corpus_counts)

    if not total_counts:
        ap.error("No token counts collected: pass --serve-bin/--model, --corpus, or --load-counts")

    if args.save_counts:
        out_c = Path(args.save_counts)
        out_c.parent.mkdir(parents=True, exist_ok=True)
        out_c.write_text(
            json.dumps({str(k): v for k, v in total_counts.most_common()}, indent=2),
            encoding="utf-8",
        )

    sizes = [int(s.strip()) for s in args.sizes.split(",") if s.strip()]
    total_occ = sum(total_counts.values())
    gen_occ = sum(gen_counts.values())
    corp_occ = sum(corpus_counts.values())

    print(
        f"Counted {total_occ:,} total token occurrences across {len(total_counts):,} unique IDs "
        f"(mandatory={len(mandatory):,}: special={len(tok.special_ids):,}, single_byte={len(tok.single_byte_ids):,})"
    )
    for n in sizes:
        ids = build_shortlist(total_counts, tok.vocab_size, mandatory, n)
        out_path = Path(f"{args.out_prefix}_{n}.bin")
        write_draft_vocab_bin(out_path, ids)
        id_set = set(ids)
        cov = sum(v for k, v in total_counts.items() if k in id_set)
        pct = 100.0 * cov / total_occ if total_occ > 0 else 0.0
        extra = ""
        if gen_occ > 0 and corp_occ > 0:
            g_cov = 100.0 * sum(v for k, v in gen_counts.items() if k in id_set) / gen_occ
            c_cov = 100.0 * sum(v for k, v in corpus_counts.items() if k in id_set) / corp_occ
            extra = f" (model-gen: {g_cov:.2f}%, corpus: {c_cov:.2f}%)"
        print(f"  N={n:6d} -> {out_path} ({out_path.stat().st_size:,} bytes) | coverage: {pct:.2f}% ({cov:,}/{total_occ:,}){extra}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
