import os
import json
import pandas as pd
import re
import logging
from datetime import datetime
from pathlib import Path

from LLM import Call_OpenAI, Call_Gemini, Call_DeepSeek
from relevant_col_gen import get_relevant_cols
from subqueries import get_subqueries
from query_attribution import attribution


def col_filter_table(cols, df):
    missing = [col for col in cols if col not in df.columns]
    if missing:
        raise ValueError(f"Columns not found in DataFrame: {missing}")

    # Include only selected columns + row_index
    filtered_df = df[["row_id"] + cols]
    return filtered_df


def make_unique(headers):
    counts = {}
    unique = []
    for h in headers:
        counts[h] = counts.get(h, 0) + 1
        if counts[h] == 1:
            unique.append(h)
        else:
            unique.append(f"{h}_{counts[h]}")
    return unique


def convert_to_df(table_rows):
    max_cols = max(len(row) for row in table_rows)
    fill_value = ""
    padded_rows = [row + [fill_value] * (max_cols - len(row)) for row in table_rows]
    raw_header = padded_rows[0]

    header = make_unique(raw_header)
    padded_rows = [header] + padded_rows[1:]

    row_numbers = list(range(len(padded_rows)))
    df = pd.DataFrame(padded_rows, columns=header)
    df.insert(0, "row_id", row_numbers)
    df = df.apply(pd.to_numeric, errors="ignore")
    return df


def map_to_original_cols(ans, column_headers, relevant_cols):
    col_dict = {}
    for column_index in range(len(column_headers)):
        col_dict[column_headers[column_index]] = column_index

    mapped = []
    for cell in ans:
        if not cell:
            continue
        if not isinstance(cell, (list, tuple)) or len(cell) < 2:
            continue
        row_idx, col_idx = int(cell[0]), int(cell[1])
        # Skip malformed column indices
        if col_idx < 0 or col_idx >= len(relevant_cols):
            continue
        header_name = relevant_cols[col_idx]
        if header_name not in col_dict:
            continue
        orig_col_idx = col_dict[header_name]
        mapped.append([row_idx, orig_col_idx])
    return mapped


def parse_attribution(text, column_headers, relevant_cols):
    pattern = re.compile(r"\[(.*?)\]$")
    final_answer = []

    for line in text.splitlines():
        line = line.strip()
        stack = []
        for ch in line:
            if ch in ["(", "[", ","] or ch.isnumeric():
                stack.append(ch)
            elif ch in [")", "]"]:
                res = ""
                while stack:
                    x = stack.pop()
                    if x in ["(", "["]:
                        break
                    res += x
                try:
                    tup = eval("(" + res[::-1] + ")")
                    # Only keep proper (row, col) 2-tuples
                    if isinstance(tup, tuple) and len(tup) == 2:
                        final_answer.append(tup)
                except Exception:
                    continue

    return map_to_original_cols(final_answer, column_headers, relevant_cols)


def run():
    all_results = []
    root_dir = Path(__file__).resolve().parent.parent
    file_path = root_dir / "Datasets" / "Totto" / "totto_processed.jsonl"
    model_name = "gpt-4o"
    out_dir = "totto_results"
    os.makedirs(out_dir, exist_ok=True)
    output_file_path = os.path.join(out_dir, f"totto_answer_attribution_{model_name}_traceback.json")

    log_dir = Path(__file__).resolve().parent / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = log_dir / f"totto_{model_name}_traceback.log"
    logging.basicConfig(filename=str(log_file), level=logging.INFO, format="%(asctime)s - %(message)s")

    with file_path.open("r", encoding="utf-8") as file:
        for idx, line in enumerate(file, start=1):
            data = json.loads(line)

            example_id = data.get("example_id")
            question = data.get("question")
            answer = data.get("answer")
            table_array = data.get("table_array")
            if not table_array:
                continue
            column_headers = table_array[0]
            highlighted_cells = data.get("highlighted_cells")
            table_page_title = data.get("table_page_title")
            table_title = table_page_title or f"Totto-{example_id}"

            logging.info(table_array)
            logging.info(question)
            logging.info("-" * 50)
            logging.info(answer)
            logging.info(highlighted_cells)

            df = convert_to_df(table_array)

            subqueries = get_subqueries(question, answer, column_headers, table_title)
            logging.info(subqueries)

            relevant_cols = get_relevant_cols(question, subqueries, answer, column_headers, table_title)
            logging.info(relevant_cols)

            try:
                col_df = col_filter_table(relevant_cols, df)
            except ValueError:
                # Fallback: use all non-row_id columns
                relevant_cols = [c for c in df.columns if c != "row_id"]
                col_df = col_filter_table(relevant_cols, df)

            row_df = col_df

            attributed_queries = attribution(subqueries, table_title, row_df, relevant_cols, answer)
            logging.info("-" * 50)
            logging.info(attributed_queries)

            corrected = parse_attribution(attributed_queries, column_headers, relevant_cols)
            logging.info(corrected)

            all_results.append(
                {
                    "example_id": example_id,
                    "result": corrected,
                    "relevant_column_headers": relevant_cols,
                    "highlighted_cell_ids": highlighted_cells,
                }
            )

            with open(output_file_path, "w", encoding="utf-8") as f_out:
                json.dump(all_results, f_out, ensure_ascii=False, indent=4)

            print(f"Done for example-{idx}")


if __name__ == "__main__":
    run()
