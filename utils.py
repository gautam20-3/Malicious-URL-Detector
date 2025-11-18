import math
from collections import Counter


def entropy(s: str) -> float:
    """
    Compute Shannon entropy of a string.
    Useful as a simple lexical feature: higher entropy often means more randomness.
    """
    if not s:
        return 0.0

    p, length = Counter(s), float(len(s))
    return -sum((count / length) * math.log(count / length, 2) for count in p.values())


def get_tokens(url: str):
    """
    Tokenizer similar to the original project:
    - split by '/', then '-'
    - then split by '.'
    - remove duplicates and 'com'
    Returns a list of string tokens.
    """
    if not isinstance(url, str):
        url = str(url)

    tokens_by_slash = url.split('/')
    all_tokens = []

    for part in tokens_by_slash:
        tokens = part.split('-')
        tokens_by_dot = []
        for token in tokens:
            temp_tokens = token.split('.')
            tokens_by_dot.extend(temp_tokens)

        all_tokens.extend(tokens)
        all_tokens.extend(tokens_by_dot)

    # unique tokens
    all_tokens = list(set(all_tokens))

    # remove very common token
    if 'com' in all_tokens:
        all_tokens.remove('com')

    return all_tokens
