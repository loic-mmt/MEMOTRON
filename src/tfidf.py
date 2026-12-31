from collections import Counter

import numpy as np

from .tokenizer import tokenize


def features(text):
    tokens = tokenize(text)
    pairs = [f"{a} {b}" for a, b in zip(tokens, tokens[1:])]
    return tokens + pairs


class TFIDF:
    def fit(self, texts):
        # count each feature at most once per message
        df = Counter()
        for text in texts :
            df.update(set(features(text))) # set : same words only counted once

        # assign one column to each feature seen during training
        self.vocab = {term: i for i, term in enumerate(sorted(df))}
        frequencies = np.array([df[term] for term in self.vocab])
        self.idf = np.log((1 + len(texts)) / (1 + frequencies)) + 1
        return self

    def transform(self, texts):
        # one row per message | unkown features have no column
        matrix = np.zeros((len(texts), len(self.vocab)))
        for row, text in enumerate(texts):
            for term, count in Counter(features(text)).items():
                if term in self.vocab:
                    matrix[row, self.vocab[term]] = count

        # weight the counts and normalize each non-empty row
        matrix *= self.idf
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        # if all words are unknown: where=norms > 0 keeps line to 0
        return np.divide(matrix, norms, out=matrix, where=norms > 0)