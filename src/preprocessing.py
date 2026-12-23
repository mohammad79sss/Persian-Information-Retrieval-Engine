import re
import string
from hazm import Normalizer, stopwords_list, Stemmer

DIACRITICS_RE = re.compile(r'[\u064B-\u065F\u0670]')
PUNCT_TABLE = str.maketrans('', '', string.punctuation + '،؛؟«»')


class PersianPreprocessor:
    def __init__(self, custom_stopwords=None):
        self.normalizer = Normalizer()
        self.stemmer = Stemmer()
        raw_stops = set(stopwords_list())
        if custom_stopwords:
            raw_stops.update(custom_stopwords)
        self.stopwords = {
            self._unify_chars(w).replace('\u200c', ' ')
            for w in raw_stops
        }

    def _unify_chars(self, text):
        return text.replace('ي', 'ی').replace('ى', 'ی').replace('ك', 'ک')

    def preprocess(
        self,
        text,
        strip_diacritics=True,
        zwnj_to_space=False,
        drop_stopwords=True,
        clean_punct=True,
        use_stemmer=False,
    ):
        if not text or not isinstance(text, str):
            return []

        text = self._unify_chars(text).lower()

        if strip_diacritics:
            text = DIACRITICS_RE.sub('', text)

        if zwnj_to_space:
            text = text.replace('\u200c', ' ')

        if clean_punct:
            text = text.translate(PUNCT_TABLE)

        tokens = text.split()

        if drop_stopwords:
            tokens = [t for t in tokens if t not in self.stopwords]

        if use_stemmer:
            tokens = [self.stemmer.stem(t) for t in tokens]

        return tokens

    def preprocess_mode(self, text, mode='phase1'):
        if mode == 'phase1':
            if not text or not isinstance(text, str):
                return []
            text = self.normalizer.normalize(text).lower().translate(PUNCT_TABLE)
            text = re.sub(r'\s+', ' ', text).strip()
            return [t for t in text.split() if t not in self.stopwords]

        configs = {
            'P0': dict(strip_diacritics=False, zwnj_to_space=False, drop_stopwords=False, clean_punct=False),
            'P1': dict(strip_diacritics=True, zwnj_to_space=False, drop_stopwords=False, clean_punct=False),
            'P2': dict(strip_diacritics=True, zwnj_to_space=True, drop_stopwords=False, clean_punct=False),
            'P3': dict(strip_diacritics=True, zwnj_to_space=True, drop_stopwords=True, clean_punct=False),
        }
        return self.preprocess(text, **configs[mode])