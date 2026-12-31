import re


# compile the pattern once and reuse it for every message.
# VERBOSE lets us put each pattern on its own line with a comment.
# les | séparent les trois motifs possibles
TOKEN_PATTERN = re.compile(
    r"""
    [a-z]+(?:'[a-z]+)*  # english words, including contractions like don't
    | \d+               # consecutive digits form one token, e.g. 404.
    | [!?]              # keep each question mark and exclamation mark.
    """,
    re.VERBOSE,
)

def tokenize(text: str)-> list[str]:
    # treat uppercase and lowercase alike, and normalize curly apostrophes.
    normalized = text.lower().replace("’", "'")
    # Normalize informal spellings before extracting tokens.
    normalized = re.sub(r"\blets\b", "let's", normalized)
    normalized = re.sub(r"\bgo{3,}\b", "go", normalized)

    # return every matching token in the order it appears.
    return TOKEN_PATTERN.findall(normalized)