import os
import json
import pandas as pd
import time
import re
from datetime import datetime
from pathlib import Path
from LLM import Call_OpenAI, Call_Gemini, Call_DeepSeek
from relevant_col_gen import get_relevant_cols
from query_attribution import attribution
from subqueries import get_subqueries
import logging
from database import DataBase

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
	print('original:\n', table_rows)
	fill_value = ''
	# Step 2: Normalize each row to have max_cols entries
	padded_rows = [row + [fill_value] * (max_cols - len(row)) for row in table_rows]
	raw_header = padded_rows[0]

	header = make_unique(raw_header)
	padded_rows = [header] + padded_rows[1:]

	# Step 4: Add row ids
	row_numbers = list(range(len(padded_rows)))
	# Step 5: Build DataFrame with row number column
	df = pd.DataFrame(padded_rows, columns=header)
	df.insert(0, "row_id", row_numbers)
	# Try to coerce datatypes
	df = df.apply(pd.to_numeric, errors='ignore')
	return df

def map_to_original_cols(ans,column_headers,relevant_cols):
	col_dict = {}
	for column_index in range(len(column_headers)):
		col_dict[column_headers[column_index]] = column_index
	print("Column Headers : ",column_headers,"\nRelevant Columns : ",relevant_cols)
	mapped = []
	for cell in ans:
		if not cell:
			continue
		# Expect (row_idx, col_idx_within_relevant_cols)
		if not isinstance(cell, (list, tuple)) or len(cell) < 2:
			continue
		row_idx, col_idx = int(cell[0]), int(cell[1])
		# Guard against malformed column indices
		if col_idx < 0 or col_idx >= len(relevant_cols):
			continue
		header_name = relevant_cols[col_idx]
		if header_name not in col_dict:
			continue
		orig_col_idx = col_dict[header_name]
		mapped.append([row_idx, orig_col_idx])
	return mapped

def parse_attribution(text,column_headers,relevant_cols):
	pattern = re.compile(r'\[(.*?)\]$')

	final_answer = []

	# Split into lines and search for matches
	for line in text.splitlines():
		line = line.strip()
		print('line: ',line)
		'''
		match = pattern.search(line)

		if match:
			content = match.group(1).strip()  # The part inside [ ... ]
			content = '['+content+']'
			if content:
				try:
					lists = eval(content)
					print('lists', lists)

					# for l in lists:
					# 	if len(l) > 1:
					# 		final_answer.extend(l)
					# 	else:
					# 		final_answer.append(l)

				except:
					continue
				
			else:
				# If there's no content (i.e. an empty []), just store an empty tuple
				final_answer.append(())
		'''

		st = []
		for char in line:
			if char in ["(","[",","] or char.isnumeric():
				st.append(char)
			elif char in [")","]"]:
				res = ''
				while st:
					ch = st.pop()
					if ch in ["(","["]:
						break
					res+=ch
				try:
					tup = eval('('+res[::-1]+')')
					# Keep only (row, col) style 2-tuples; skip stray ints/singles
					if isinstance(tup, tuple) and len(tup) == 2:
						final_answer.append(tup)
				except Exception:
					continue


	final_ans = map_to_original_cols(final_answer,column_headers,relevant_cols)

	return final_ans


def main():
	all_results = []
	# Resolve dataset path relative to repo root (parent of this file's directory)
	root_dir = Path(__file__).resolve().parent.parent
	file_path = root_dir / 'Datasets' / 'FetaQA' / 'fetaQA_dev_processed.jsonl'
	model_name = 'gpt-4o'
	output_file_path = Path("fetaqa_results") / f'fetaqa_answer_attribution_{model_name}_withrows_1.json'
	count = 0
	# Ensure logs directory exists next to this file
	log_dir = Path(__file__).resolve().parent / "logs"
	log_dir.mkdir(parents=True, exist_ok=True)
	log_file = log_dir / f'fetaqa_{model_name}_attribution_withrows_1.log'
	logging.basicConfig(filename=str(log_file), level=logging.INFO, format='%(asctime)s - %(message)s')
			
	with file_path.open("r", encoding="utf-8") as file:
		for line in file:
			count += 1
			
			
			data = json.loads(line)

			# Extract desired fields
			feta_id = data.get("feta_id")
			question = data.get("question")
			answer = data.get("answer")
			table_array = data.get("table_array")
			column_headers = table_array[0]
			highlighted_cell_ids = data.get("highlighted_cells")
			table_page_title = data.get("table_page_title")
			table_section_title = data.get("table_section_title")
			table_title = f"{table_page_title} - {table_section_title}"
			#table_title = f"AITQA-{feta_id}"
			print("Question:",question)
			print("Answer:",answer)

			# Insert table into database
			# df = convert_to_df(table_array)
			# database = DataBase()
			# database.upload_table(table_title, df)

			logging.info(table_array)
			logging.info(question)

			logging.info('-'*50)
			logging.info(answer)
			logging.info(highlighted_cell_ids)
			
			# Build DataFrame once per example
			df = convert_to_df(table_array)

			#sub queries
			subqueries = get_subqueries(question,answer,column_headers,table_title)
			logging.info(subqueries)
			
			#relevant col extraction
			relevant_cols = get_relevant_cols(question, subqueries, answer, column_headers, table_title)
			logging.info(relevant_cols)

			# Column filtering (keep only relevant columns + row_id)
			col_df = col_filter_table(relevant_cols, df)
			print("Relevant Columns df : ",col_df)

			# Row filtering: for now, skip SQL-based selection and
			# operate on the column-filtered DataFrame directly.
			row_df = col_df

			# attribution of subqueries with Table
			attributed_queries = attribution(subqueries, table_title, row_df, relevant_cols,answer)

			logging.info('-'*50)
			logging.info(attributed_queries)
			# print('attributed_queries: ', attributed_queries)

			corrected_attributed_queries = parse_attribution(attributed_queries,column_headers,relevant_cols)
			print('corrected_attributed_queries: ', corrected_attributed_queries)

			logging.info('-'*50)
			logging.info(corrected_attributed_queries)

			logging.info('-'*50)

			logging.info('-'*50)
			logging.info('\n\n')
			# Final Answer attribution
			all_results.append({"feta_id": feta_id, "result": corrected_attributed_queries, "relevant_column_headers": relevant_cols,
								"highlighted_cell_ids": highlighted_cell_ids})

			
			# Ensure output directory exists
			output_file_path.parent.mkdir(parents=True, exist_ok=True)
			with output_file_path.open("w", encoding="utf-8") as f:
				json.dump(all_results, f, indent=4)
			

			print(f"Done for query-{count}")

main()
