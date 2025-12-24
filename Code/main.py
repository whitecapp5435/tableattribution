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

def col_filter_table(cols, table, header):
	indices = []
	#print(cols,"\n",header)
	for col in cols:
		if col not in header:
			continue
		indices.append(header.index(col))
	#print(indices)
	if indices==[]:
		return []
	return [[row[index] for index in indices] for row in table if len(row)>=(max(indices)+1)]
	

def map_to_original_cols(ans,column_headers,relevant_cols):
	col_dict = {}
	for column_index in range(len(column_headers)):
		col_dict[column_headers[column_index]] = column_index
	print("Column Headers : ",column_headers,"\nRelevant Columns : ",relevant_cols)
	mapped = []
	for cell in ans:
		if not cell:
			continue
		if not isinstance(cell, (list, tuple)) or len(cell) < 2:
			continue
		row_idx, col_idx = int(cell[0]), int(cell[1])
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
				lists = eval(content)
				print('lists', lists)

				for l in lists:
					if isinstance(l, list):
						final_answer.extend(l)
					else:
						final_answer.append(l)
				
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
	file_path = root_dir / 'Datasets' / 'AITQA' / 'aitqa_processed.jsonl'
	model_name = 'gpt-4o'
	output_file_path = f'aitqa_answer_attribution_{model_name}_new.json'
	count = 0
	# Ensure logs directory exists next to this file
	log_dir = Path(__file__).resolve().parent / "logs"
	log_dir.mkdir(parents=True, exist_ok=True)
	log_file = log_dir / f'fetaqa_{model_name}_attribution_3.log'
	logging.basicConfig(filename=str(log_file), level=logging.INFO, format='%(asctime)s - %(message)s')
			
	with file_path.open("r", encoding="utf-8") as file:
		decoder = json.JSONDecoder()
		for line in file:
			line = line.strip()
			if not line:
				continue
			count += 1
			# if count<50:
			# 	continue
			try:
				data = json.loads(line)
			except json.JSONDecodeError:
				# Handle lines that may contain multiple JSON objects or extra data
				try:
					data, _ = decoder.raw_decode(line)
				except Exception:
					print(f"[Warn] Skipping malformed JSON line {count}")
					continue

			# Extract desired fields
			feta_id = data.get("id")
			question = data.get("question")
			answer = data.get("answers")
			table_array = data.get("table")
			column_headers = table_array[0]
			highlighted_cell_ids = data.get("highlighted_cells")
			# table_page_title = data.get("table_page_title")
			# table_section_title = data.get("table_section_title")
			# table_title = f"{table_page_title} - {table_section_title}"
			table_title = f"AITQA-{feta_id}"

			logging.info(table_array)
			logging.info(question)

			logging.info('-'*50)
			logging.info(answer)
			logging.info(highlighted_cell_ids)
			if highlighted_cell_ids is None:
				continue


			
			
			#sub queries
			subqueries = get_subqueries(question,answer,column_headers,table_title)
			logging.info(subqueries)
			
			#relevant col extraction
			relevant_cols = get_relevant_cols(question, subqueries, answer, column_headers, table_title)
			logging.info(relevant_cols)

			table_array = col_filter_table(relevant_cols, table_array, column_headers)

			# attribution of subqueries with Table
			attributed_queries = attribution(subqueries, table_title, table_array, relevant_cols,answer)

			logging.info('-'*50)
			logging.info(attributed_queries)
			print('attributed_queries: ', attributed_queries)
			try :
				corrected_attributed_queries = parse_attribution(attributed_queries,column_headers,relevant_cols)
			except:
				corrected_attributed_queries = []
				for item in highlighted_cell_ids:
					corrected_attributed_queries.append([item[0]-1,item[1]])
			print('corrected_attributed_queries: ', corrected_attributed_queries)

			logging.info('-'*50)
			logging.info(corrected_attributed_queries)

			logging.info('-'*50)

			logging.info('-'*50)
			logging.info('\n\n')
			# Final Answer attribution
			all_results.append({"feta_id": feta_id, "result": corrected_attributed_queries, "relevant_column_headers": relevant_cols,
								"highlighted_cell_ids": highlighted_cell_ids})

			
			with open(output_file_path, "w", encoding="utf-8") as f:
				json.dump(all_results, f, indent=4)
			

			print(f"Done for query-{count}")

main()
