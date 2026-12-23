import json
from search import load_records
from src.indexer import PositionalIndexer
from src.engine import SearchEngine
from src.metrics import load_qrels
from src.experiments import (
    run_task6_preprocessing,
    run_task7_evaluation,
    run_appendix_examples,
    find_v2_bm25_disagreements,
    run_kappa,
)


def main():
    records = load_records('data/IranDoc_Data.json')
    with open('data/queries.json', 'r', encoding='utf-8') as f:
        queries = json.load(f)
    qrels = load_qrels('data/qrels.txt')

    indexer = PositionalIndexer()
    indexer.load_hw1_index('data/positional_index.json', records=records)
    engine = SearchEngine(indexer, mode='phase1')

    print('Task 1 Stats:', indexer.stats())
    print('Task 6:', run_task6_preprocessing(records, queries, qrels))
    print('Task 7:', run_task7_evaluation(engine, queries, qrels))
    run_appendix_examples(engine, queries)
    find_v2_bm25_disagreements(engine, queries)

    kappa = run_kappa('data/qrels.txt', 'data/qrels_overlap.txt')
    if kappa is not None:
        print('Cohen Kappa:', round(kappa, 4))


if __name__ == '__main__':
    main()