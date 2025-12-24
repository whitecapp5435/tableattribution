import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Tuple
import re


def load_json(path: Path):
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def build_table_meta(citebench: List[Dict[str, Any]]) -> Dict[Tuple[str, str, str], Dict[str, Any]]:
    lut: Dict[Tuple[str, str, str], Dict[str, Any]] = {}
    for it in citebench:
        key = (
            str(it.get("dataset")),
            str(it.get("qid")),
            str(it.get("example_id")),
        )
        table = it.get("table") or []
        headers = table[0] if table and table[0] else []
        lut[key] = {
            "num_cols": len(headers),
            "headers": [str(h) for h in headers],
        }
    return lut


STOPWORDS = {
    "the",
    "a",
    "an",
    "of",
    "in",
    "on",
    "for",
    "to",
    "and",
    "or",
    "at",
    "by",
    "from",
    "with",
    "per",
    "as",
    "is",
    "are",
    "was",
    "were",
    "be",
    "been",
    "being",
    "this",
    "that",
    "these",
    "those",
}


def _norm_tokens(text: str) -> List[str]:
    text = text.lower()
    text = re.sub(r"[^a-z0-9]+", " ", text)
    toks = [t for t in text.split() if t and t not in STOPWORDS]
    return toks


def main():
    parser = argparse.ArgumentParser(
        description="Convert GenerationPrograms outputs (row documents) into cell-level CITEBENCH predictions."
    )
    parser.add_argument(
        "--gprog-output",
        default="generationprograms-main/output/gpt4o_citebench_program.json",
        help="GenerationPrograms output JSON.",
    )
    parser.add_argument(
        "--citebench",
        default="Datasets/CITEBENCH.json",
        help="Original CITEBENCH JSON.",
    )
    parser.add_argument(
        "--results-root",
        default="results/GENPROG",
        help="Root directory to store converted predictions.",
    )
    parser.add_argument(
        "--style",
        default="program",
        help="Style label used for eval_citebench_all.py --styles.",
    )
    args = parser.parse_args()

    cb_items: List[Dict[str, Any]] = load_json(Path(args.citebench))
    tbl_meta = build_table_meta(cb_items)

    data = load_json(Path(args.gprog_output))

    model_id = "GenerationPrograms__gpt4o"
    out_dir = Path(args.results_root) / model_id
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / f"{args.style}.json"

    results: List[Dict[str, Any]] = []

    for dat in data:
        meta = dat.get("meta") or {}
        dataset = str(meta.get("dataset"))
        qid = str(meta.get("qid"))
        example_id = str(meta.get("example_id"))
        key = (dataset, qid, example_id)

        meta_info = tbl_meta.get(key, {})
        headers: List[str] = meta_info.get("headers", [])
        ncols = meta_info.get("num_cols", len(headers))

        # --- Map GenerationPrograms citations to row ids ---
        # We follow the paper more closely by using the citations
        # attached to the *final output sentences*, not all intermediate
        # module operations.
        citation_map: Dict[str, Dict[str, List[int]]] = dat.get("citation", {}) or {}
        final_text = str(dat.get("output_sentence_level") or dat.get("output") or "")
        # Strip bracketed indices like [0], [12] from the final text
        cleaned = re.sub(r"\[\d+\]", "", final_text).strip()
        out_tokens = set(_norm_tokens(cleaned))
        doc_ids = set()

        for sent_text, cite in citation_map.items():
            # Simple match: final output sentence (without citations)
            # should contain this sentence or vice versa.
            base = sent_text.strip()
            if not base:
                continue
            if base in cleaned or cleaned in base:
                for doc_id, _sent_ids in cite.items():
                    try:
                        doc_ids.add(int(doc_id))
                    except Exception:
                        continue

        # --- Determine which columns within each cited row are actually mentioned ---
        # Heuristic: match header tokens against the final output tokens.
        header_tokens: List[Tuple[int, List[str]]] = []
        for idx, h in enumerate(headers):
            header_tokens.append((idx, _norm_tokens(h)))

        cells: List[List[int]] = []
        for doc_id in doc_ids:
            row_idx = doc_id  # rows are 1-based (data rows) in build step
            cols_for_row: List[int] = []
            for col_idx, h_toks in header_tokens:
                if not h_toks:
                    continue
                if any(t in out_tokens for t in h_toks):
                    cols_for_row.append(col_idx)

            # If we failed to match any header tokens, skip this row entirely
            # (stricter mapping, closer to attribute-level grounding).
            for c in cols_for_row:
                cells.append([row_idx, c])

        # deduplicate
        dedup = []
        seen = set()
        for r, c in cells:
            key_rc = (int(r), int(c))
            if key_rc in seen:
                continue
            seen.add(key_rc)
            dedup.append([int(r), int(c)])

        rec = {
            "dataset": dataset,
            "qid": meta.get("qid"),
            "example_id": meta.get("example_id"),
            "result": dedup,
            "model": model_id,
            "prompt_style": args.style,
            "raw_output": dat.get("output_sentence_level") or dat.get("output", ""),
        }
        results.append(rec)

    with out_file.open("w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    print(f"[Saved] {out_file} ({len(results)} examples)")


if __name__ == "__main__":
    main()
