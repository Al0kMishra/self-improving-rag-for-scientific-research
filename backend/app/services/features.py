import math
import re

FEATURE_NAMES = (
    "semantic",
    "similarity",
    "recency",
    "feedback",
    "lexical_overlap",
    "title_overlap",
    "recency_x_intent",
    "is_abstract",
    "section_results",
    "section_method",
    "section_related",
    "section_intro",
    "section_conclusion",
    "section_other",
    "log_length",
)

SECTION_KINDS = (
    ("results", re.compile(r"result|experiment|evaluation|ablation|benchmark|finding|analysis|empirical", re.I)),
    ("related", re.compile(r"related|background|prior work|literature|preliminar", re.I)),
    ("method", re.compile(r"method|approach|model|architecture|framework|algorithm|training|design|proposed", re.I)),
    ("intro", re.compile(r"introduction|overview|motivation", re.I)),
    ("conclusion", re.compile(r"conclusion|discussion|limitation|future work|summary", re.I)),
)
WORD = re.compile(r"[a-z0-9][a-z0-9\-\+]*")


def section_kind(section: str | None, source: str) -> str:
    if source == "abstract":
        return "abstract"
    for kind, pattern in SECTION_KINDS:
        if section and pattern.search(section):
            return kind
    return "other"


def overlap(keywords: list[str], text: str) -> float:
    if not keywords:
        return 0.0
    words = set(WORD.findall(text.lower()))
    hits = 0
    for keyword in keywords:
        parts = keyword.lower().replace("-", " ").split()
        if parts and all(part in words for part in parts):
            hits += 1
    return hits / len(keywords)


def chunk_features(
    *,
    semantic: float,
    similarity: float,
    recency: float,
    feedback: float,
    keywords: list[str],
    text: str,
    title: str,
    section: str | None,
    source: str,
    recency_intent: bool,
) -> dict[str, float]:
    kind = section_kind(section, source)
    features = {
        "semantic": semantic,
        "similarity": similarity,
        "recency": recency,
        "feedback": feedback,
        "lexical_overlap": overlap(keywords, text),
        "title_overlap": overlap(keywords, title),
        "recency_x_intent": recency if recency_intent else 0.0,
        "is_abstract": 1.0 if kind == "abstract" else 0.0,
        "log_length": min(math.log1p(len(text)) / math.log1p(2000), 1.5),
    }
    for name in ("results", "method", "related", "intro", "conclusion", "other"):
        features[f"section_{name}"] = 1.0 if kind == name else 0.0
    return features


def feature_vector(features: dict[str, float], names: tuple[str, ...] | list[str] = FEATURE_NAMES) -> list[float]:
    return [float(features.get(name, 0.0)) for name in names]
