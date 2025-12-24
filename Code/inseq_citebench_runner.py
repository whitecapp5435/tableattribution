import os

# Keep HF cache on scratch by default (HPC-friendly), but don't override user env.
os.environ.setdefault("HF_HOME", "/scratch/jpark284/hf_home")
os.environ.setdefault("HF_HUB_CACHE", os.path.join(os.environ["HF_HOME"], "hub"))
os.environ.setdefault("TRANSFORMERS_CACHE", os.path.join(os.environ["HF_HOME"], "transformers"))

import argparse
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple


def read_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def normalize_answer(ans: Any) -> str:
    if ans is None:
        return ""
    if isinstance(ans, list):
        return "\n".join(str(x) for x in ans)
    return str(ans)


_WORD_RE = re.compile(r"[A-Za-z0-9]+")


def _words(text: str) -> List[str]:
    return _WORD_RE.findall(text.lower())


def select_rows_lexical(
    table: Sequence[Sequence[Any]],
    question: str,
    answer: str,
    max_rows: int,
) -> List[int]:
    """Select a subset of row indices (including header row 0) to keep the prompt short.

    Uses a cheap lexical-overlap score between each row and (question + answer).
    """
    n_rows = len(table)
    if max_rows <= 0 or n_rows <= max_rows:
        return list(range(n_rows))
    if n_rows <= 1:
        return [0] if n_rows == 1 else []

    query_words = {w for w in _words(f"{question} {answer}") if len(w) >= 3}
    if not query_words:
        # Fall back to first rows.
        return list(range(min(max_rows, n_rows)))

    scored: List[Tuple[int, int]] = []
    for r in range(1, n_rows):
        row_text = " ".join(str(x) for x in table[r]).lower()
        # Count unique word hits to avoid over-weighting repeats.
        hits = sum(1 for w in query_words if w in row_text)
        scored.append((hits, r))

    scored.sort(key=lambda x: (-x[0], x[1]))
    keep = {0}
    for _hits, r in scored[: max_rows - 1]:
        keep.add(r)
    # Preserve original row order for readability.
    return sorted(keep)


def sanitize_cell(value: Any) -> str:
    s = "" if value is None else str(value)
    s = re.sub(r"\s+", " ", s).strip()
    return s


@dataclass(frozen=True)
class CellSpan:
    start: int
    end: int
    row: int
    col: int


def format_table_with_cell_spans(
    table: Sequence[Sequence[Any]],
    row_indices: Sequence[int],
    max_cols: int = 0,
    max_cell_chars: int = 0,
    include_cell_markers: bool = False,
) -> Tuple[str, List[CellSpan]]:
    """Formats the table into text while recording per-cell character spans.

    The output contains lightweight markers like `[[r,c]]` before each cell to make
    it easy to debug; spans only cover the *cell text* (not the marker).
    """

    parts: List[str] = []
    spans: List[CellSpan] = []
    pos = 0

    def append(seg: str) -> None:
        nonlocal pos
        parts.append(seg)
        pos += len(seg)

    for r in row_indices:
        if r < 0 or r >= len(table):
            continue
        row = table[r]
        if max_cols > 0:
            row = row[:max_cols]
        append(f"R{r} | ")
        for c, cell in enumerate(row):
            if include_cell_markers:
                append(f"[[{r},{c}]] ")
            cell_text = sanitize_cell(cell)
            if max_cell_chars and len(cell_text) > max_cell_chars:
                cell_text = cell_text[: max_cell_chars - 1] + "…"
            start = pos
            append(cell_text)
            end = pos
            spans.append(CellSpan(start=start, end=end, row=r, col=c))
            append(" | ")
        append("\n")

    return "".join(parts), spans


def get_offsets(tokenizer, text: str) -> List[Tuple[int, int]]:
    enc = tokenizer(
        text,
        add_special_tokens=True,
        truncation=False,
        return_offsets_mapping=True,
    )
    offsets = enc.get("offset_mapping")
    if offsets is None:
        raise RuntimeError(
            "Tokenizer did not return offsets (need a fast tokenizer). "
            "Try using a *TokenizerFast variant."
        )
    if offsets and isinstance(offsets[0], list):
        # Batch dimension
        offsets = offsets[0]
    return [(int(s), int(e)) for (s, e) in offsets]


def token_scores_to_cell_scores(
    token_scores: Sequence[float],
    offsets: Sequence[Tuple[int, int]],
    spans: Sequence[CellSpan],
) -> Dict[Tuple[int, int], float]:
    """Aggregate per-token scores into per-cell scores using char-span overlap."""
    if not spans:
        return {}
    spans_sorted = sorted(spans, key=lambda x: x.start)

    cell_scores: Dict[Tuple[int, int], float] = {}
    span_idx = 0
    for score, (s, e) in zip(token_scores, offsets):
        if e <= s:
            continue
        # Advance until current span could overlap.
        while span_idx < len(spans_sorted) and spans_sorted[span_idx].end <= s:
            span_idx += 1
        if span_idx >= len(spans_sorted):
            break
        sp = spans_sorted[span_idx]
        if sp.start < e and sp.end > s:
            cell_scores[(sp.row, sp.col)] = cell_scores.get((sp.row, sp.col), 0.0) + float(score)
    return cell_scores


def pick_cells(
    cell_scores: Dict[Tuple[int, int], float],
    top_k: int,
    threshold_ratio: float,
    max_cells: int,
) -> List[List[int]]:
    if not cell_scores:
        return []
    items = list(cell_scores.items())
    items.sort(key=lambda kv: kv[1], reverse=True)

    if threshold_ratio > 0.0:
        max_score = items[0][1]
        if not math.isfinite(max_score) or max_score <= 0:
            return []
        keep = [kv for kv in items if kv[1] >= (max_score * threshold_ratio)]
    else:
        k = top_k if top_k > 0 else 0
        keep = items[:k] if k else []

    if max_cells > 0:
        keep = keep[:max_cells]
    return [[r, c] for (r, c), _score in keep]


def safe_model_id(name: str) -> str:
    return str(name).replace("/", "__")


def _coerce_token_id(value: Any) -> Optional[int]:
    if value is None:
        return None
    if isinstance(value, (list, tuple)):
        if not value:
            return None
        try:
            return int(value[0])
        except Exception:
            return None
    try:
        return int(value)
    except Exception:
        return None


def normalize_eos_token_id(attribution_model) -> None:
    """Inseq's HF wrapper assumes eos_token_id is a scalar, but some configs use a list."""
    eos_id = _coerce_token_id(getattr(attribution_model, "eos_token_id", None))
    if eos_id is None:
        eos_id = _coerce_token_id(getattr(attribution_model.model.config, "eos_token_id", None))
    if eos_id is None:
        return
    attribution_model.eos_token_id = eos_id
    if getattr(attribution_model.model.config, "eos_token_id", None) is not None:
        attribution_model.model.config.eos_token_id = eos_id
    if getattr(attribution_model.model, "generation_config", None) is not None:
        if getattr(attribution_model.model.generation_config, "eos_token_id", None) is not None:
            attribution_model.model.generation_config.eos_token_id = eos_id
    if getattr(attribution_model, "tokenizer", None) is not None:
        tok = attribution_model.tokenizer
        if getattr(tok, "eos_token_id", None) is not None:
            try:
                tok.eos_token_id = eos_id
            except Exception:
                pass


def prepare_hf_tokenizer_and_ids(model_name: str):
    """Best-effort load of HF tokenizer + sane scalar special token ids."""
    from transformers import AutoTokenizer  # type: ignore

    tok = AutoTokenizer.from_pretrained(model_name)
    bos_id = _coerce_token_id(getattr(tok, "bos_token_id", None))
    eos_id = _coerce_token_id(getattr(tok, "eos_token_id", None))
    pad_id = _coerce_token_id(getattr(tok, "pad_token_id", None))

    if eos_id is None:
        eos_id = bos_id
    if bos_id is None:
        bos_id = eos_id
    if pad_id is None:
        pad_id = eos_id

    # Make padding usable if the tokenizer doesn't define it.
    if getattr(tok, "pad_token", None) is None and getattr(tok, "eos_token", None) is not None:
        try:
            tok.pad_token = tok.eos_token
        except Exception:
            pass

    model_kwargs: Dict[str, Any] = {}
    if bos_id is not None:
        model_kwargs["bos_token_id"] = int(bos_id)
    if eos_id is not None:
        model_kwargs["eos_token_id"] = int(eos_id)
    if pad_id is not None:
        model_kwargs["pad_token_id"] = int(pad_id)

    return tok, model_kwargs


def build_prompt_and_spans(
    table: Sequence[Sequence[Any]],
    question: str,
    answer: str,
    max_rows: int,
    max_cols: int,
    max_cell_chars: int,
    include_cell_markers: bool,
) -> Tuple[str, List[CellSpan], List[int]]:
    row_indices = select_rows_lexical(table, question, answer, max_rows=max_rows)
    table_text, spans = format_table_with_cell_spans(
        table,
        row_indices=row_indices,
        max_cols=max_cols,
        max_cell_chars=max_cell_chars,
        include_cell_markers=include_cell_markers,
    )

    table_prefix = "Table:\n"
    span_offset = len(table_prefix)
    spans_in_prompt = [CellSpan(start=sp.start + span_offset, end=sp.end + span_offset, row=sp.row, col=sp.col) for sp in spans]

    prompt = "\n".join(
        [
            "Table:",
            table_text.rstrip(),
            "",
            f"Question: {question}",
            "Answer:",
            "",
        ]
    )
    return prompt, spans_in_prompt, row_indices


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run an Inseq-based table attribution baseline on CITEBENCH and emit CITEBENCH-style cell predictions."
    )
    parser.add_argument("--dataset", default="Datasets/CITEBENCH.json", help="Path to CITEBENCH.json")
    parser.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct", help="HF model name or local path")
    parser.add_argument(
        "--method",
        default="attention",
        help="Inseq attribution method (e.g., attention, integrated_gradients, input_x_gradient, saliency).",
    )
    parser.add_argument("--limit", type=int, default=0, help="Max examples to run (0=all)")
    parser.add_argument("--outdir", default="results/INSEQ", help="Results root (compatible with eval_citebench_all.py)")
    parser.add_argument("--style", default="", help="Style label for output JSON (defaults to method name)")
    parser.add_argument("--max-rows", type=int, default=80, help="Max table rows to include (0=all)")
    parser.add_argument("--max-cols", type=int, default=0, help="Max table columns to include (0=all)")
    parser.add_argument("--max-cell-chars", type=int, default=0, help="Truncate each cell text to N chars (0=disable)")
    parser.add_argument(
        "--include-cell-markers",
        action="store_true",
        help="Include verbose `[[row,col]]` markers in the prompt (debugging; increases token length).",
    )
    parser.add_argument(
        "--max-input-tokens",
        type=int,
        default=0,
        help="Hard cap on prompt token length (0=disable). Strongly recommended for --method attention.",
    )
    parser.add_argument(
        "--min-rows",
        type=int,
        default=4,
        help="Minimum rows to keep when shrinking prompts to satisfy --max-input-tokens (includes header).",
    )
    parser.add_argument("--top-k-cells", type=int, default=5, help="Predict top-K cells per example (0=disable)")
    parser.add_argument(
        "--threshold-ratio",
        type=float,
        default=0.0,
        help="If >0, select all cells with score >= max_score * ratio (overrides top-k).",
    )
    parser.add_argument("--max-cells", type=int, default=50, help="Hard cap on predicted cells per example (0=none)")
    parser.add_argument("--save-every", type=int, default=10, help="Write partial JSON output every N examples")
    parser.add_argument(
        "--method-kwargs",
        default="",
        help="JSON dict of extra kwargs forwarded to model.attribute() (e.g. '{\"n_steps\": 20}').",
    )
    args = parser.parse_args()

    items = read_json(Path(args.dataset))
    if not isinstance(items, list):
        raise ValueError("Dataset must be a JSON array")
    effective_limit = len(items) if args.limit <= 0 else min(args.limit, len(items))
    items = items[:effective_limit]
    print(f"[Info] Loaded {len(items)} examples from {args.dataset}")

    try:
        import inseq  # type: ignore
        import torch  # type: ignore
    except Exception as e:
        raise RuntimeError(
            "Missing dependencies. Run this script inside the same env where you run inseq (torch+transformers). "
            f"Original import error: {type(e).__name__}: {e}"
        ) from e

    style = args.style.strip() or args.method
    model_id = safe_model_id(args.model)

    print(f"[Loading] inseq model={args.model} method={args.method}")
    # Some models (e.g., Gemma) ship configs with missing/invalid special token ids.
    # We pre-load the tokenizer and force scalar bos/eos/pad ids into the model config at load time.
    tok_override = None
    model_kwargs_override: Dict[str, Any] = {}
    try:
        tok_override, model_kwargs_override = prepare_hf_tokenizer_and_ids(args.model)
    except Exception:
        tok_override = None
        model_kwargs_override = {}

    model = inseq.load_model(args.model, args.method, tokenizer=tok_override, model_kwargs=model_kwargs_override)
    normalize_eos_token_id(model)

    # Ensure padding token exists for HF tokenizers when padding=True.
    tok = model.tokenizer
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    pad_id = tok.pad_token_id
    if getattr(model.model.config, "pad_token_id", None) is None:
        model.model.config.pad_token_id = pad_id
    if getattr(model.model, "generation_config", None) is not None:
        model.model.generation_config.pad_token_id = pad_id
    if getattr(model.model.config, "use_cache", None) is not None:
        model.model.config.use_cache = False

    extra_kwargs: Dict[str, Any] = {}
    if args.method_kwargs.strip():
        extra_kwargs = json.loads(args.method_kwargs)
        if not isinstance(extra_kwargs, dict):
            raise ValueError("--method-kwargs must be a JSON dict")

    out_dir = Path(args.outdir) / model_id
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / f"{style}.json"

    results: List[Dict[str, Any]] = []
    max_input_tokens = int(args.max_input_tokens)
    if max_input_tokens <= 0 and str(args.method).strip().lower() == "attention":
        # Attention weights are O(seq_len^2 * layers * heads) and inseq moves them to CPU.
        # Without a token cap, a single long-table example can trigger the Linux OOM killer.
        max_input_tokens = 512
        print(f"[Info] Using --max-input-tokens={max_input_tokens} (implicit) for attention to avoid OOM-kill.")

    for i, item in enumerate(items):
        dataset = str(item.get("dataset"))
        qid = item.get("qid")
        example_id = item.get("example_id")

        table = item.get("table")
        if not isinstance(table, list) or not table or not isinstance(table[0], list):
            results.append(
                {
                    "dataset": dataset,
                    "qid": qid,
                    "example_id": example_id,
                    "result": [],
                    "model": model_id,
                    "prompt_style": style,
                    "error": "invalid_table",
                }
            )
            continue

        question = str(item.get("question", "")).strip()
        answer = normalize_answer(item.get("answer"))

        row_budget = int(args.max_rows) if int(args.max_rows) > 0 else len(table)
        row_budget = max(1, row_budget)
        cell_char_budget = int(args.max_cell_chars)
        col_budget = int(args.max_cols)
        include_cell_markers = bool(args.include_cell_markers)
        prompt, spans_in_prompt, row_indices = build_prompt_and_spans(
            table=table,
            question=question,
            answer=answer,
            max_rows=row_budget,
            max_cols=col_budget,
            max_cell_chars=cell_char_budget,
            include_cell_markers=include_cell_markers,
        )
        if max_input_tokens > 0:
            # Shrink rows until prompt fits in the token budget.
            token_len = int(len(tok(prompt, add_special_tokens=True, truncation=False).input_ids))
            while True:
                if token_len <= max_input_tokens:
                    break
                if row_budget <= int(args.min_rows):
                    break
                row_budget = max(int(args.min_rows), row_budget // 2)
                prompt, spans_in_prompt, row_indices = build_prompt_and_spans(
                    table=table,
                    question=question,
                    answer=answer,
                    max_rows=row_budget,
                    max_cols=col_budget,
                    max_cell_chars=cell_char_budget,
                    include_cell_markers=include_cell_markers,
                )
                token_len = int(len(tok(prompt, add_special_tokens=True, truncation=False).input_ids))

            # If we're still too long, optionally fall back to truncating cell text (safe default for attention).
            if token_len > max_input_tokens and cell_char_budget <= 0:
                for budget in (96, 64, 48, 32, 24):
                    cell_char_budget = budget
                    prompt, spans_in_prompt, row_indices = build_prompt_and_spans(
                        table=table,
                        question=question,
                        answer=answer,
                        max_rows=row_budget,
                        max_cols=col_budget,
                        max_cell_chars=cell_char_budget,
                        include_cell_markers=include_cell_markers,
                    )
                    token_len = int(len(tok(prompt, add_special_tokens=True, truncation=False).input_ids))
                    if token_len <= max_input_tokens:
                        break

            # If still too long and columns are unlimited, try shrinking columns.
            if token_len > max_input_tokens and col_budget <= 0:
                for budget in (12, 10, 8, 6, 5, 4, 3):
                    col_budget = budget
                    prompt, spans_in_prompt, row_indices = build_prompt_and_spans(
                        table=table,
                        question=question,
                        answer=answer,
                        max_rows=row_budget,
                        max_cols=col_budget,
                        max_cell_chars=cell_char_budget,
                        include_cell_markers=include_cell_markers,
                    )
                    token_len = int(len(tok(prompt, add_special_tokens=True, truncation=False).input_ids))
                    if token_len <= max_input_tokens:
                        break

            if token_len > max_input_tokens and str(args.method).strip().lower() == "attention":
                results.append(
                    {
                        "dataset": dataset,
                        "qid": qid,
                        "example_id": example_id,
                        "result": [],
                        "model": model_id,
                        "prompt_style": style,
                        "inseq_method": args.method,
                        "error": f"prompt_too_long: {token_len} tokens > {max_input_tokens}",
                    }
                )
                continue

        generated = prompt + answer

        try:
            out = model.attribute(
                prompt,
                generated_texts=generated,
                show_progress=False,
                output_step_attributions=False,
                **extra_kwargs,
            )
            seq = out.sequence_attributions[0]
            # Some methods (e.g., attention for decoder-only models) return target-side attributions only.
            # We always want per-token scores for the *prompt/prefix* tokens.
            if seq.source_attributions is not None:
                src_attr = torch.nan_to_num(seq.source_attributions)
                if src_attr.ndim > 2:
                    src_attr = src_attr.sum(dim=tuple(range(2, src_attr.ndim)))
                token_scores_t = src_attr.abs().sum(dim=1).detach().float().cpu()
            elif seq.target_attributions is not None:
                tgt_attr = torch.nan_to_num(seq.target_attributions)
                if tgt_attr.ndim > 2:
                    tgt_attr = tgt_attr.sum(dim=tuple(range(2, tgt_attr.ndim)))
                prefix_len = int(seq.attr_pos_start)
                token_scores_t = tgt_attr[:prefix_len, :].abs().sum(dim=1).detach().float().cpu()
            else:
                raise RuntimeError("No attributions returned (source_attributions and target_attributions are None).")
            token_scores = token_scores_t.tolist()

            offsets = get_offsets(tok, prompt)
            min_len = min(len(token_scores), len(offsets))
            token_scores = token_scores[:min_len]
            offsets = offsets[:min_len]

            cell_scores = token_scores_to_cell_scores(token_scores, offsets, spans_in_prompt)
            pred_cells = pick_cells(
                cell_scores,
                top_k=args.top_k_cells,
                threshold_ratio=args.threshold_ratio,
                max_cells=args.max_cells,
            )

            rec: Dict[str, Any] = {
                "dataset": dataset,
                "qid": qid,
                "example_id": example_id,
                "result": pred_cells,
                "model": model_id,
                "prompt_style": style,
                "inseq_method": args.method,
                "rows_in_prompt": row_indices,
            }
        except Exception as e:
            rec = {
                "dataset": dataset,
                "qid": qid,
                "example_id": example_id,
                "result": [],
                "model": model_id,
                "prompt_style": style,
                "inseq_method": args.method,
                "error": f"{type(e).__name__}: {e}",
            }

        results.append(rec)

        if args.save_every and ((i + 1) % int(args.save_every) == 0):
            out_file.write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        if (i + 1) % 10 == 0 or (i + 1) == len(items):
            print(f"[Progress] {i+1}/{len(items)}")

    out_file.write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[Saved] {out_file} ({len(results)} examples)")


if __name__ == "__main__":
    main()
