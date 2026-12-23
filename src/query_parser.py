import re


class QueryParser:
    def __init__(self, preprocessor):
        self.preprocessor = preprocessor

    def parse(self, query, mode='phase1'):
        must_phrases = []
        not_phrases = []
        must_terms = []
        not_terms = []

        pattern = re.compile(r'(?P<neg>\bNOT\s+)?(?:"(?P<phrase>[^"]+)"|(?P<word>\S+))')
        for match in pattern.finditer(query):
            is_neg = bool(match.group('neg'))
            phrase = match.group('phrase')
            word = match.group('word')

            if phrase is not None:
                tokens = self.preprocessor.preprocess_mode(phrase, mode=mode)
                if tokens:
                    if is_neg:
                        not_phrases.append(tokens)
                    else:
                        must_phrases.append(tokens)
            elif word and word != 'AND' and word != 'NOT':
                tokens = self.preprocessor.preprocess_mode(word, mode=mode)
                if tokens:
                    if is_neg:
                        not_terms.extend(tokens)
                    else:
                        must_terms.extend(tokens)

        query_tokens = list(must_terms)
        for p in must_phrases:
            query_tokens.extend(p)

        return {
            'must_terms': must_terms,
            'not_terms': not_terms,
            'must_phrases': must_phrases,
            'not_phrases': not_phrases,
            'query_tokens': query_tokens,
        }