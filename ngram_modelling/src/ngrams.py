def build_ngrams(n, corpus):
    """ Generate ngrams from the corpus
    :param n: length of ngrams
    :param corpus: Text used to create ngrams from
    :return: Tuples of the ngrams up to context size and the target
    """
    return [
        (
            [corpus[i - j - 1] for j in range(n)],
            corpus[i]
        )
        for i in range(n, len(corpus))
    ]