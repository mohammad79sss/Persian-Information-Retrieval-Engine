from src.query_parser import QueryParser
from src.scorers import Scorers


class SearchEngine:
    def __init__(self, indexer, mode='phase1'):
        self.indexer = indexer
        self.mode = mode
        self.parser = QueryParser(indexer.preprocessor)
        self.scorers = Scorers(indexer)

    def _term_docs(self, term):
        return {doc_id for doc_id, _, _ in self.indexer.get_postings(term)}

    def _phrase_docs(self, phrase_tokens):
        if not phrase_tokens:
            return set()
        postings_maps = [
            {doc_id: set(positions) for doc_id, _, positions in self.indexer.get_postings(t)}
            for t in phrase_tokens
        ]
        common_docs = set.intersection(*(set(m.keys()) for m in postings_maps))
        matched = set()
        for doc_id in common_docs:
            first_positions = postings_maps[0][doc_id]
            for pos in first_positions:
                if all((pos + offset) in postings_maps[offset][doc_id] for offset in range(1, len(phrase_tokens))):
                    matched.add(doc_id)
                    break
        return matched

    def _filter_candidates(self, parsed):
        candidates = set(self.indexer.doc_lengths.keys())
        has_positive = bool(parsed['must_terms'] or parsed['must_phrases'])

        if has_positive and ('AND' in parsed.get('raw_query', '') or parsed['must_phrases']):
            for term in parsed['must_terms']:
                candidates &= self._term_docs(term)
            for phrase in parsed['must_phrases']:
                candidates &= self._phrase_docs(phrase)

        for term in parsed['not_terms']:
            candidates -= self._term_docs(term)
        for phrase in parsed['not_phrases']:
            candidates -= self._phrase_docs(phrase)

        return candidates

    def search(self, query, k=10, scorer='bm25'):
        parsed = self.parser.parse(query, mode=self.mode)
        parsed['raw_query'] = query

        if not parsed['query_tokens']:
            return []

        candidates = self._filter_candidates(parsed)
        if not candidates:
            return []

        if scorer == 'v1':
            scores = self.scorers.score_v1(parsed['query_tokens'], candidates=candidates)
        elif scorer == 'v2':
            scores = self.scorers.score_v2(parsed['query_tokens'], candidates=candidates)
        else:
            scores = self.scorers.score_bm25(parsed['query_tokens'], candidates=candidates)

        ranked = sorted(scores.items(), key=lambda x: (-x[1], x[0]))[:k]
        return [
            (rank, doc_id, self.indexer.doc_titles.get(doc_id, ''), score)
            for rank, (doc_id, score) in enumerate(ranked, start=1)
        ]