import argparse
import json
import re
from src.indexer import PositionalIndexer
from src.engine import SearchEngine


def load_records(path):
    with open(path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    for i, item in enumerate(data):
        if 'doc_id' not in item:
            url = item.get('url', '')
            match = re.search(r'/articles/([a-zA-Z0-9]+)', url) if isinstance(url, str) else None
            item['doc_id'] = match.group(1) if match else str(item.get('id', i))
        if 'text' in item and 'abstract' not in item:
            item['abstract'] = item['text']
    return data


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('query', type=str)
    parser.add_argument('--k', type=int, default=10)
    parser.add_argument('--scorer', choices=['v1', 'v2', 'bm25'], default='bm25')
    parser.add_argument('--data', type=str, default='data/IranDoc_Data.json')
    parser.add_argument('--index', type=str, default='data/positional_index.json')
    args = parser.parse_args()

    records = load_records(args.data)
    indexer = PositionalIndexer()
    indexer.load_hw1_index(args.index, records=records)
    engine = SearchEngine(indexer, mode='phase1')

    results = engine.search(args.query, k=args.k, scorer=args.scorer)
    if not results:
        print('No results found.')
        return

    for rank, doc_id, title, score in results:
        print(f'({rank}, {doc_id}, {title}, {score:.4f})')


if __name__ == '__main__':
    main()