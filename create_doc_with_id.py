from search import load_records

records = load_records('data/IranDoc_Data.json')

with open('data/docs_list.txt', 'w', encoding='utf-8') as f:
    for i, r in enumerate(records, start=1):
        line = f"{i:3d} | {r['doc_id']} | {r.get('title', '')}"
        print(line)
        f.write(line + '\n')