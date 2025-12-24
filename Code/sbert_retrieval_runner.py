import argparse
import json
import os
from pathlib import Path
from typing import Dict, List

import torch
from sentence_transformers import SentenceTransformer, util

from LLM import Call_OpenAI


def read_json(path: Path):
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def build_input_block(item: Dict) -> Dict[str, str]:
    table = item.get("table")
    if not table or not isinstance(table, list) or not table[0]:
        raise ValueError("Invalid table format; expected first row as header")

    column_headers = table[0]
    table_rows = table[1:]

    question = str(item.get("question", "")).strip()
    questions_list = f"1. {question}"

    ans = item.get("answer")
    if isinstance(ans, list):
        original_answer = "\n".join(str(a) for a in ans)
    else:
        original_answer = str(ans) if ans is not None else ""

    return {
        "column_headers": column_headers,
        "table_rows": table_rows,
        "questions_list": questions_list,
        "original_answer": original_answer,
    }


def load_prefix(path: Path) -> str:
    return path.read_text(encoding="utf-8").strip()


def fill_prompt(prefix: str, block: Dict, rows_subset: List[List[str]]) -> str:
    import json as _json

    headers = block["column_headers"]
    questions_list = block["questions_list"]
    original_answer = block["original_answer"]

    rows_json = _json.dumps(rows_subset, ensure_ascii=False)
    headers_json = _json.dumps(headers, ensure_ascii=False)

    parts = [
        prefix,
        "",
        "Input :",
        f"<Relevant-Columns>: {headers_json}",
        f"<Table-Rows>: {rows_json}",
        "<Questions>:",
        questions_list,
        "<Original-Answer>:",
        original_answer,
        "",
        "Output:",
        "",
    ]
    return "\n".join(parts)


_TUPLE_RE = __import__("re").compile(r"\(\s*(\d+)\s*,\s*(\d+)\s*\)")


def parse_cell_tuples(text: str) -> List[List[int]]:
    seen = set()
    out: List[List[int]] = []
    for m in _TUPLE_RE.finditer(text):
        r = int(m.group(1))
        c = int(m.group(2))
        key = (r, c)
        if key not in seen:
            seen.add(key)
            out.append([r, c])
    return out


def main():
    parser = argparse.ArgumentParser(
        description="Sentence-BERT retrieval + GPT-4o attribution on CITEBENCH"
    )
    parser.add_argument("--dataset", default="Datasets/CITEBENCH.json")
    parser.add_argument(
        "--sbert-model",
        default="sentence-transformers/all-MiniLM-L6-v2",
        help="Sentence-BERT model name",
    )
    parser.add_argument(
        "--gpt-model", default="gpt-4o", help="OpenAI model name for attribution"
    )
    parser.add_argument(
        "--top-k-rows",
        type=int,
        default=10,
        help="Number of table rows to keep per example",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Maximum examples to run (0 = all)",
    )
    parser.add_argument(
        "--outdir",
        default="results/SBERT",
        help="Root directory to store results",
    )
    parser.add_argument(
        "--style",
        default="retrieval",
        help="Style label stored in results (for eval_citebench_all.py --styles)",
    )
    args = parser.parse_args()

    data = read_json(Path(args.dataset))
    if not isinstance(data, list):
        raise ValueError("Dataset must be a JSON array")

    effective_limit = len(data) if args.limit <= 0 else min(args.limit, len(data))
    items = data[:effective_limit]

    print(f"[Info] Loaded {len(items)} examples from {args.dataset}")

    # Load models
    print(f"[Loading] Sentence-BERT: {args.sbert_model}")
    sbert = SentenceTransformer(args.sbert_model)
    print(f"[Loading] OpenAI model via Call_OpenAI: {args.gpt_model}")
    llm = Call_OpenAI(model=args.gpt_model)

    prefix = load_prefix(Path("Prompts/answer_attribution.txt"))

    # Prepare output directory structure compatible with eval_citebench_all.py
    model_id = f"SentenceBERT__{args.sbert_model.split('/')[-1]}__{args.gpt_model}"
    out_dir = Path(args.outdir) / model_id
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / f"{args.style}.json"

    results: List[Dict] = []

    for i, item in enumerate(items):
        block = build_input_block(item)
        headers = block["column_headers"]
        table_rows = block["table_rows"]

        # If the table is already small, keep all rows
        if len(table_rows) <= args.top_k_rows:
            selected_rows = table_rows
        else:
            # Encode rows and query
            row_texts = [" | ".join(str(x) for x in row) for row in table_rows]
            row_emb = sbert.encode(
                row_texts, convert_to_tensor=True, show_progress_bar=False
            )
            query_text = f"Question: {item.get('question','')}\nAnswer: {block['original_answer']}"
            query_emb = sbert.encode(
                query_text, convert_to_tensor=True, show_progress_bar=False
            )
            scores = util.cos_sim(query_emb, row_emb)[0]
            k = min(args.top_k_rows, scores.size(0))
            topk = torch.topk(scores, k=k)
            # row indices relative to table_rows (0-based, header already removed)
            row_indices = sorted(int(idx) for idx in topk.indices.tolist())
            selected_rows = [table_rows[j] for j in row_indices]

        prompt = fill_prompt(prefix, block, selected_rows)

        try:
            text = llm.call(prompt)
        except Exception as e:
            text = f"[GENERATION_ERROR] {e}"

        tuples = parse_cell_tuples(text)

        # Map row indices to match CITEBENCH convention:
        # highlighted_cells use row indices in the full table
        # (including header at index 0). Our prompt uses 0-based
        # indices over data rows only (table[1:]), so we shift rows by +1.
        dataset_name = str(item.get("dataset"))
        mapped_tuples: List[List[int]] = []
        for r, c in tuples:
            rr = r + 1  # data-row index -> full-table index
            mapped_tuples.append([rr, c])

        rec = {
            "dataset": dataset_name,
            "qid": item.get("qid"),
            "example_id": item.get("example_id"),
            "result": mapped_tuples,
            "model": model_id,
            "prompt_style": args.style,
            "raw_output": text,
        }
        results.append(rec)

        if (i + 1) % 10 == 0 or (i + 1) == len(items):
            print(f"[Progress] {i+1}/{len(items)} examples processed")

    with out_file.open("w", encoding="utf-8") as f_out:
        json.dump(results, f_out, ensure_ascii=False, indent=2)

    print(f"[Saved] {out_file} ({len(results)} examples)")


if __name__ == "__main__":
    main()
