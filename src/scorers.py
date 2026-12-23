import math
from collections import Counter, defaultdict


class Scorers:
    def __init__(self, indexer):
        self.indexer = indexer
        self.N = indexer.N
        self.avgdl = (
            sum(indexer.doc_lengths.values()) / self.N if self.N > 0 else 0.0
        )
        self.doc_norms = self._compute_v2_norms()

    def _idf(self, term):
        df = self.indexer.df.get(term, 0)
        return math.log(self.N / df) if df > 0 else 0.0

    def _bm25_idf(self, term):
        df = self.indexer.df.get(term, 0)
        if df == 0:
            return 0.0
        return math.log((self.N - df + 0.5) / (df + 0.5) + 1)

    def _compute_v2_norms(self):
        norm_sq = defaultdict(float)
        for term, postings in self.indexer.index.items():
            idf = self._idf(term)
            for doc_id, tf, _ in postings:
                w = (1 + math.log(tf)) * idf
                norm_sq[doc_id] += w * w
        return {doc_id: math.sqrt(val) for doc_id, val in norm_sq.items()}

    def score_v1(self, query_tokens, candidates=None):
        scores = defaultdict(float)
        q_counts = Counter(query_tokens)
        for term, q_tf in q_counts.items():
            idf = self._idf(term)
            for doc_id, tf, _ in self.indexer.get_postings(term):
                if candidates is None or doc_id in candidates:
                    scores[doc_id] += (tf * idf) * q_tf
        return dict(scores)

    def score_v2(self, query_tokens, candidates=None):
        scores = defaultdict(float)
        q_counts = Counter(query_tokens)
        q_weights = {
            term: (1 + math.log(q_tf)) * self._idf(term)
            for term, q_tf in q_counts.items()
        }
        q_norm = math.sqrt(sum(w * w for w in q_weights.values()))
        if q_norm == 0:
            return {}

        for term, w_q in q_weights.items():
            idf = self._idf(term)
            for doc_id, tf, _ in self.indexer.get_postings(term):
                if candidates is None or doc_id in candidates:
                    w_d = (1 + math.log(tf)) * idf
                    scores[doc_id] += w_d * w_q

        for doc_id in scores:
            d_norm = self.doc_norms.get(doc_id, 0.0)
            scores[doc_id] = scores[doc_id] / (d_norm * q_norm) if d_norm > 0 else 0.0
        return dict(scores)

    def score_bm25(self, query_tokens, candidates=None, k1=1.2, b=0.75):
        scores = defaultdict(float)
        if self.avgdl == 0:
            return {}
        for term in set(query_tokens):
            idf = self._bm25_idf(term)
            for doc_id, tf, _ in self.indexer.get_postings(term):
                if candidates is None or doc_id in candidates:
                    dl = self.indexer.doc_lengths.get(doc_id, 0)
                    denom = tf + k1 * (1 - b + b * (dl / self.avgdl))
                    scores[doc_id] += idf * (tf * (k1 + 1)) / denom
        return dict(scores)