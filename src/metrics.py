import math


def load_qrels(path):
    qrels = {}
    with open(path, 'r', encoding='utf-8') as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 3:
                qid, doc_id, label = parts[0], parts[1], int(parts[2])
                qrels.setdefault(qid, {})[doc_id] = label
    return qrels


def precision_at_k(ranked_ids, rel_map, k):
    if k == 0:
        return 0.0
    hits = sum(1 for doc_id in ranked_ids[:k] if rel_map.get(doc_id, 0) == 1)
    return hits / k


def recall_at_k(ranked_ids, rel_map, k):
    total_rel = sum(1 for v in rel_map.values() if v == 1)
    if total_rel == 0:
        return 0.0
    hits = sum(1 for doc_id in ranked_ids[:k] if rel_map.get(doc_id, 0) == 1)
    return hits / total_rel


def average_precision(ranked_ids, rel_map):
    total_rel = sum(1 for v in rel_map.values() if v == 1)
    if total_rel == 0:
        return 0.0
    hits = 0
    prec_sum = 0.0
    for i, doc_id in enumerate(ranked_ids, start=1):
        if rel_map.get(doc_id, 0) == 1:
            hits += 1
            prec_sum += hits / i
    return prec_sum / total_rel


def mean_average_precision(ap_list):
    return sum(ap_list) / len(ap_list) if ap_list else 0.0


def ndcg_at_k(ranked_ids, rel_map, k=10):
    def dcg(rels):
        return sum((2 ** r - 1) / math.log2(i + 1) for i, r in enumerate(rels, start=1))

    actual_rels = [rel_map.get(doc_id, 0) for doc_id in ranked_ids[:k]]
    ideal_rels = sorted([v for v in rel_map.values() if v > 0], reverse=True)[:k]
    idcg = dcg(ideal_rels)
    return dcg(actual_rels) / idcg if idcg > 0 else 0.0


def reciprocal_rank(ranked_ids, rel_map):
    for i, doc_id in enumerate(ranked_ids, start=1):
        if rel_map.get(doc_id, 0) == 1:
            return 1.0 / i
    return 0.0


def evaluate_query(ranked_ids, rel_map):
    return {
        'P@1': precision_at_k(ranked_ids, rel_map, 1),
        'P@5': precision_at_k(ranked_ids, rel_map, 5),
        'P@10': precision_at_k(ranked_ids, rel_map, 10),
        'Recall@10': recall_at_k(ranked_ids, rel_map, 10),
        'AP': average_precision(ranked_ids, rel_map),
        'NDCG@10': ndcg_at_k(ranked_ids, rel_map, 10),
        'MRR': reciprocal_rank(ranked_ids, rel_map),
    }


def cohens_kappa(labels_a, labels_b):
    n = len(labels_a)
    if n == 0:
        return 0.0
    agree = sum(1 for a, b in zip(labels_a, labels_b) if a == b)
    p_o = agree / n
    p_a1 = sum(1 for a in labels_a if a == 1) / n
    p_b1 = sum(1 for b in labels_b if b == 1) / n
    p_e = (p_a1 * p_b1) + ((1 - p_a1) * (1 - p_b1))
    return (p_o - p_e) / (1 - p_e) if p_e != 1.0 else 1.0