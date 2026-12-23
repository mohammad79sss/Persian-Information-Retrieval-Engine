import csv
import os
from src.indexer import PositionalIndexer
from src.engine import SearchEngine
from src.metrics import evaluate_query, mean_average_precision, cohens_kappa, load_qrels


def write_csv(path, rows, fieldnames):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def run_task6_preprocessing(records, queries, qrels, out_dir='results'):
    modes = ['P0', 'P1', 'P2', 'P3']
    top10_by_mode = {}
    rows = []

    for mode in modes:
        indexer = PositionalIndexer()
        indexer.build_index(records, mode=mode)
        engine = SearchEngine(indexer, mode=mode)
        ap_list = []
        top10_by_mode[mode] = {}

        for q in queries:
            qid = q['query_id']
            results = engine.search(q['query'], k=indexer.N, scorer='bm25')
            ranked_ids = [r[1] for r in results]
            top10_by_mode[mode][qid] = ranked_ids[:10]
            metrics = evaluate_query(ranked_ids, qrels.get(qid, {}))
            ap_list.append(metrics['AP'])

        moved = []
        if mode != 'P0':
            prev_mode = modes[modes.index(mode) - 1]
            for q in queries:
                qid = q['query_id']
                if top10_by_mode[mode][qid] != top10_by_mode[prev_mode][qid]:
                    moved.append(qid)

        rows.append({
            'mode': mode,
            'vocab_size': indexer.vocab_size,
            'MAP': round(mean_average_precision(ap_list), 4),
            'moved_top10': ','.join(moved),
        })

    write_csv(f'{out_dir}/task6_preprocessing.csv', rows, ['mode', 'vocab_size', 'MAP', 'moved_top10'])
    return rows


def run_task7_evaluation(engine, queries, qrels, out_dir='results'):
    scorers = ['v1', 'v2', 'bm25']
    summary_rows = []
    per_query_rows = []

    for scorer in scorers:
        totals = {'MAP': [], 'P@10': [], 'Recall@10': [], 'NDCG@10': [], 'MRR': []}
        for q in queries:
            qid = q['query_id']
            results = engine.search(q['query'], k=engine.indexer.N, scorer=scorer)
            ranked_ids = [r[1] for r in results]
            m = evaluate_query(ranked_ids, qrels.get(qid, {}))

            totals['MAP'].append(m['AP'])
            totals['P@10'].append(m['P@10'])
            totals['Recall@10'].append(m['Recall@10'])
            totals['NDCG@10'].append(m['NDCG@10'])
            totals['MRR'].append(m['MRR'])

            per_query_rows.append({
                'scorer': scorer,
                'query_id': qid,
                'P@1': round(m['P@1'], 4),
                'P@5': round(m['P@5'], 4),
                'P@10': round(m['P@10'], 4),
                'Recall@10': round(m['Recall@10'], 4),
                'AP': round(m['AP'], 4),
                'NDCG@10': round(m['NDCG@10'], 4),
                'MRR': round(m['MRR'], 4),
            })

        summary_rows.append({
            'scorer': scorer,
            'MAP': round(sum(totals['MAP']) / len(totals['MAP']), 4),
            'P@10': round(sum(totals['P@10']) / len(totals['P@10']), 4),
            'Recall@10': round(sum(totals['Recall@10']) / len(totals['Recall@10']), 4),
            'NDCG@10': round(sum(totals['NDCG@10']) / len(totals['NDCG@10']), 4),
            'MRR': round(sum(totals['MRR']) / len(totals['MRR']), 4),
        })

    write_csv(
        f'{out_dir}/task7_matrix.csv',
        summary_rows,
        ['scorer', 'MAP', 'P@10', 'Recall@10', 'NDCG@10', 'MRR'],
    )
    write_csv(
        f'{out_dir}/per_query_metrics.csv',
        per_query_rows,
        ['scorer', 'query_id', 'P@1', 'P@5', 'P@10', 'Recall@10', 'AP', 'NDCG@10', 'MRR'],
    )
    return summary_rows


def run_appendix_examples(engine, queries, out_dir='results'):
    rows = []
    for q in queries[:5]:
        results = engine.search(q['query'], k=5, scorer='bm25')
        for rank, doc_id, title, score in results:
            rows.append({
                'query_id': q['query_id'],
                'query': q['query'],
                'rank': rank,
                'doc_id': doc_id,
                'title': title,
                'score': round(score, 4),
            })
    write_csv(
        f'{out_dir}/appendix_top5.csv',
        rows,
        ['query_id', 'query', 'rank', 'doc_id', 'title', 'score'],
    )
    return rows


def find_v2_bm25_disagreements(engine, queries, out_dir='results'):
    rows = []
    for q in queries:
        v2_res = engine.search(q['query'], k=10, scorer='v2')
        bm25_res = engine.search(q['query'], k=10, scorer='bm25')
        v2_ranks = {doc_id: rank for rank, doc_id, _, _ in v2_res}
        bm25_ranks = {doc_id: rank for rank, doc_id, _, _ in bm25_res}

        for doc_id in set(v2_ranks) & set(bm25_ranks):
            if v2_ranks[doc_id] != bm25_ranks[doc_id]:
                rows.append({
                    'query_id': q['query_id'],
                    'query': q['query'],
                    'doc_id': doc_id,
                    'v2_rank': v2_ranks[doc_id],
                    'bm25_rank': bm25_ranks[doc_id],
                    'rank_diff': v2_ranks[doc_id] - bm25_ranks[doc_id],
                })
    rows.sort(key=lambda r: abs(r['rank_diff']), reverse=True)
    write_csv(
        f'{out_dir}/task2_disagreements.csv',
        rows,
        ['query_id', 'query', 'doc_id', 'v2_rank', 'bm25_rank', 'rank_diff'],
    )
    return rows


def run_kappa(qrels_path, overlap_path):
    if not os.path.exists(overlap_path):
        return None
    qrels_main = load_qrels(qrels_path)
    qrels_other = load_qrels(overlap_path)
    labels_a, labels_b = [], []
    for qid, docs in qrels_other.items():
        for doc_id, label in docs.items():
            if qid in qrels_main and doc_id in qrels_main[qid]:
                labels_a.append(qrels_main[qid][doc_id])
                labels_b.append(label)
    return cohens_kappa(labels_a, labels_b)