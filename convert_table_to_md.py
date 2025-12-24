import json

# Load the original JSON data
with open('Datasets/CITEBENCH.json', 'r', encoding='utf-8') as f:
    data = json.load(f)

# Function to convert 2D list to Markdown table
def table_to_md(table):
    if not table:
        return ""
    md_lines = []
    # Header
    md_lines.append('| ' + ' | '.join(table[0]) + ' |')
    # Separator
    md_lines.append('| ' + ' | '.join(['---'] * len(table[0])) + ' |')
    # Data rows
    for row in table[1:]:
        md_lines.append('| ' + ' | '.join(row) + ' |')
    return '\n'.join(md_lines)

# Process each item
for item in data:
    if 'table' in item:
        item['table'] = table_to_md(item['table'])

# Save to new file
with open('Datasets/CITEBENCH_md.json', 'w', encoding='utf-8') as f:
    json.dump(data, f, indent=2, ensure_ascii=False)

print("Conversion completed. New file saved as CITEBENCH_md.json")