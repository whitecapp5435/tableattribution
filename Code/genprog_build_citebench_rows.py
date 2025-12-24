import argparse
import json
from pathlib import Path
from typing import Any, Dict, List


def load_citebench(path: Path) -> List[Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError("CITEBENCH.json must contain a JSON array")
    return data


def row_to_text(headers: List[str], row: List[Any], row_idx: int) -> str:
    parts = []
    for h, v in zip(headers, row):
        parts.append(f"{h}: {v}")
    joined = "; ".join(parts)
    return f"Row {row_idx}: {joined}"


def main():
    parser = argparse.ArgumentParser(
        description="Build GenerationPrograms-style data from CITEBENCH (row-as-document)."
    )
    parser.add_argument(
        "--citebench",
        default="Datasets/CITEBENCH.json",
        help="Path to unified CITEBENCH JSON.",
    )
    parser.add_argument(
        "--output",
        default="generationprograms-main/data/citebench_rows.json",
        help="Output JSON path for GenerationPrograms.",
    )
    args = parser.parse_args()

    cb_path = Path(args.citebench)
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    items = load_citebench(cb_path)

    converted: List[Dict[str, Any]] = []
    for it in items:
        table = it.get("table") or []
        if not table or not isinstance(table, list) or not table[0]:
            continue
        headers = [str(h) for h in table[0]]
        data_rows = table[1:]
        context = []
        for i, row in enumerate(data_rows, start=1):
            context.append(row_to_text(headers, row, i))

        ans = it.get("answer")
        if isinstance(ans, list):
            ans_txt = "; ".join(str(a) for a in ans)
        else:
            ans_txt = str(ans) if ans is not None else ""

        question = str(it.get("question", "")).strip()
        q_with_ans = f"{question}\n\nOriginal answer: {ans_txt}"

        converted.append(
            {
                "question": q_with_ans,
                "context": context,
                "meta": {
                    "dataset": it.get("dataset"),
                    "qid": it.get("qid"),
                    "example_id": it.get("example_id"),
                    "num_rows": len(data_rows),
                    "num_cols": len(headers),
                },
            }
        )

    with out_path.open("w", encoding="utf-8") as f:
        json.dump(converted, f, ensure_ascii=False, indent=2)

    print(f"Wrote {len(converted)} examples -> {out_path}")


if __name__ == "__main__":
    main()

