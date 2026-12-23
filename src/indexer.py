import json
from collections import defaultdict
from src.preprocessing import PersianPreprocessor


class PositionalIndexer:
    def __init__(self, preprocessor=None, separator=' '):
        self.preprocessor = preprocessor or PersianPreprocessor()
        self.separator = separator
        self.index = {}
        self.df = {}
        self.doc_lengths = {}
        self.doc_titles = {}
        self.N = 0
        self.raw_vocab_size = 0
        self.vocab_size = 0
        self.total_postings = 0

    def _merge_fields(self, record):
        title = record.get('title') or ''
        abstract = record.get('abstract') or ''
        keywords = record.get('keywords') or ''
        if isinstance(keywords, list):
            keywords = self.separator.join(str(k) for k in keywords)
        return self.separator.join([str(title), str(abstract), str(keywords)])

    def build_index(self, records, mode='phase1'):
        temp_index = defaultdict(lambda: defaultdict(list))
        raw_vocab = set()
        self.doc_lengths = {}
        self.doc_titles = {}
        self.N = len(records)

        for i, record in enumerate(records):
            doc_id = str(record.get('doc_id', record.get('id', i)))
            self.doc_titles[doc_id] = record.get('title') or ''
            text = self._merge_fields(record)
            raw_vocab.update(text.split())

            tokens = self.preprocessor.preprocess_mode(text, mode=mode)
            self.doc_lengths[doc_id] = len(tokens)

            for pos, token in enumerate(tokens):
                temp_index[token][doc_id].append(pos)

        self.index = {
            term: [
                (doc_id, len(positions), positions)
                for doc_id, positions in postings.items()
            ]
            for term, postings in temp_index.items()
        }
        self.df = {term: len(postings) for term, postings in self.index.items()}
        self.raw_vocab_size = len(raw_vocab)
        self.vocab_size = len(self.index)
        self.total_postings = sum(self.df.values())

    def get_postings(self, term):
        return self.index.get(term, [])

    def stats(self):
        return {
            'N': self.N,
            'raw_vocab_size': self.raw_vocab_size,
            'vocab_size': self.vocab_size,
            'total_postings': self.total_postings,
        }

    def save_index(self, filepath):
        data = {
            'index': self.index,
            'df': self.df,
            'doc_lengths': self.doc_lengths,
            'doc_titles': self.doc_titles,
            'N': self.N,
            'raw_vocab_size': self.raw_vocab_size,
            'vocab_size': self.vocab_size,
            'total_postings': self.total_postings,
        }
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False)

    def load_index(self, filepath):
        with open(filepath, 'r', encoding='utf-8') as f:
            data = json.load(f)
        self.index = {
            term: [tuple(p) for p in postings]
            for term, postings in data['index'].items()
        }
        self.df = data['df']
        self.doc_lengths = data['doc_lengths']
        self.doc_titles = data['doc_titles']
        self.N = data['N']
        self.raw_vocab_size = data['raw_vocab_size']
        self.vocab_size = data['vocab_size']
        self.total_postings = data['total_postings']

    def load_hw1_index(self, index_path, records=None):
        with open(index_path, 'r', encoding='utf-8') as f:
            data = json.load(f)

        raw_index = data['index']
        self.doc_lengths = data['doc_lengths']
        self.N = len(self.doc_lengths)

        self.index = {
            term: [
                (doc_id, len(positions), positions)
                for doc_id, positions in postings.items()
            ]
            for term, postings in raw_index.items()
        }
        self.df = {term: len(postings) for term, postings in self.index.items()}
        self.vocab_size = len(self.index)
        self.total_postings = sum(self.df.values())

        if records:
            raw_vocab = set()
            self.doc_titles = {}
            for i, record in enumerate(records):
                doc_id = str(record.get('doc_id', record.get('id', i)))
                self.doc_titles[doc_id] = record.get('title') or ''
                raw_vocab.update(self._merge_fields(record).split())
            self.raw_vocab_size = len(raw_vocab)