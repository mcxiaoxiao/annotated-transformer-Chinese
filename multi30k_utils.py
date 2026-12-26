"""Cross-platform Multi30k loading utilities for The Annotated Transformer.

Provides two parallel ways to load Multi30k and build vocabularies:
1. Modern practice (recommended for PyTorch >= 2.4): load Multi30k via
   Hugging Face ``datasets`` (``bentrevett/multi30k``) with a lightweight,
   drop-in ``SimpleVocab`` so no deprecated ``torchtext`` dependency is needed.
2. Legacy ``torchtext`` compatibility fix (Windows / Linux / macOS): patch
   ``torchtext.datasets.multi30k._filter_fn`` to exclude macOS AppleDouble
   metadata files (``._*`` / ``__MACOSX``) regardless of OS path separators,
   and clean any stale AppleDouble-corrupted cache files from previous runs.
"""

from collections import Counter
from collections.abc import Sequence
import os

APPLEDOUBLE_MAGIC = b"\x00\x05\x16\x07"
DEFAULT_HF_DATASET = "bentrevett/multi30k"

_SPLIT_PREFIX = {
    "train": "train",
    "valid": "val",
    "test": "test",
}

_HF_SPLIT_MAP = {
    "train": "train",
    "valid": "validation",
    "test": "test",
}


class SimpleVocab:
    """Minimal drop-in replacement for ``torchtext.vocab.Vocab``."""

    def __init__(self, tokens, default_index=None):
        self._itos = list(tokens)
        self._stoi = {tok: idx for idx, tok in enumerate(self._itos)}
        self._default_index = default_index

    def set_default_index(self, index):
        self._default_index = index

    def __len__(self):
        return len(self._itos)

    def __contains__(self, token):
        return token in self._stoi

    def __getitem__(self, token):
        if token in self._stoi:
            return self._stoi[token]
        if self._default_index is not None:
            return self._default_index
        raise KeyError(token)

    def __call__(self, tokens):
        return [self[token] for token in tokens]

    def get_stoi(self):
        return self._stoi

    def get_itos(self):
        return self._itos


def build_vocab_from_iterator(
    iterator,
    min_freq=1,
    specials=None,
    special_first=True,
):
    """Build a ``SimpleVocab`` from an iterator of token lists."""
    counter = Counter()
    for tokens in iterator:
        counter.update(tokens)

    specials = list(specials) if specials else []
    special_set = set(specials)

    sorted_tokens = sorted(
        (
            (tok, freq)
            for tok, freq in counter.items()
            if freq >= min_freq and tok not in special_set
        ),
        key=lambda item: (-item[1], item[0]),
    )
    vocab_tokens = [tok for tok, _ in sorted_tokens]

    if special_first:
        ordered = specials + vocab_tokens
    else:
        ordered = vocab_tokens + specials

    return SimpleVocab(ordered)


def to_map_style_dataset(iter_data):
    """Convert an iterable dataset into a map-style sequence for DataLoader."""
    if isinstance(iter_data, Sequence):
        return iter_data
    return list(iter_data)


def is_appledouble_file(filepath):
    """Return True if ``filepath`` starts with the macOS AppleDouble header."""
    try:
        with open(filepath, "rb") as f:
            return f.read(4) == APPLEDOUBLE_MAGIC
    except OSError:
        return False


def _safe_multi30k_filter_fn(split, language_pair, i, x):
    """Filter tar members strictly by basename, excluding macOS metadata.

    Handles both POSIX (``/``) and Windows (``\\``) path separators produced by
    ``os.path.normpath`` inside ``torchdata``'s ``TarArchiveLoader``.
    """
    normalized_parts = x[0].replace("\\", "/").split("/")
    if "__MACOSX" in normalized_parts:
        return False
    filename = normalized_parts[-1]
    if filename.startswith("._"):
        return False
    return filename == f"{_SPLIT_PREFIX[split]}.{language_pair[i]}"


def clean_appledouble_cache(roots=None):
    """Remove cached Multi30k split files corrupted by AppleDouble metadata."""
    candidate_dirs = []
    seen = set()

    def _add_dir(path):
        if not path:
            return
        abs_path = os.path.abspath(os.path.expanduser(path))
        for d in (os.path.join(abs_path, "datasets", "Multi30k"), abs_path):
            if d not in seen:
                seen.add(d)
                candidate_dirs.append(d)

    if roots is not None:
        if isinstance(roots, (str, os.PathLike)):
            _add_dir(os.fspath(roots))
        else:
            for r in roots:
                _add_dir(os.fspath(r))

    try:
        from torchtext import _CACHE_DIR

        _add_dir(_CACHE_DIR)
    except Exception:
        pass

    _add_dir(".data")

    target_names = {
        f"{prefix}.{lang}"
        for prefix in _SPLIT_PREFIX.values()
        for lang in ("de", "en", "fr")
    }

    removed = []
    for directory in candidate_dirs:
        if not os.path.isdir(directory):
            continue
        for name in target_names:
            filepath = os.path.join(directory, name)
            if os.path.isfile(filepath) and is_appledouble_file(filepath):
                os.remove(filepath)
                removed.append(filepath)
    return removed


def patch_torchtext_multi30k(roots=None):
    """Patch ``torchtext.datasets.multi30k`` to ignore macOS AppleDouble files.

    Safe to call on Windows, Linux, and macOS. Also removes stale AppleDouble
    cache files so previously broken environments recover automatically.
    """
    import torchtext.datasets.multi30k as multi30k

    multi30k._filter_fn = _safe_multi30k_filter_fn
    return clean_appledouble_cache(roots=roots)


def load_multi30k_torchtext(
    root=None,
    split=("train", "valid", "test"),
    language_pair=("de", "en"),
):
    """Load Multi30k via patched ``torchtext`` (legacy compatibility path)."""
    import torchtext.datasets as tt_datasets

    patch_torchtext_multi30k(roots=[root] if root is not None else None)
    kwargs = {"split": split, "language_pair": language_pair}
    if root is not None:
        kwargs["root"] = root
    return tt_datasets.Multi30k(**kwargs)


def load_multi30k_hf(
    language_pair=("de", "en"),
    split=("train", "valid", "test"),
    dataset_name=DEFAULT_HF_DATASET,
):
    """Load Multi30k via Hugging Face ``datasets`` (recommended modern path)."""
    from datasets import load_dataset

    src_lang, tgt_lang = language_pair
    hf_ds = load_dataset(dataset_name)

    def _extract_split(split_name):
        hf_split = _HF_SPLIT_MAP[split_name]
        return [(row[src_lang], row[tgt_lang]) for row in hf_ds[hf_split]]

    if isinstance(split, str):
        return _extract_split(split)
    return tuple(_extract_split(s) for s in split)


def load_multi30k(
    language_pair=("de", "en"),
    split=("train", "valid", "test"),
    backend="auto",
    root=None,
):
    """Load Multi30k using either Hugging Face ``datasets`` or patched ``torchtext``.

    Args:
        language_pair: Tuple of ``(src_lang, tgt_lang)``, default ``("de", "en")``.
        split: Split name or tuple of split names from ``("train", "valid", "test")``.
        backend: ``"auto"`` (prefer Hugging Face ``datasets``, fall back to patched
            ``torchtext``), ``"hf"``, or ``"torchtext"``.
        root: Optional cache root directory for the ``"torchtext"`` backend.
    """
    if backend == "hf":
        return load_multi30k_hf(language_pair=language_pair, split=split)
    if backend == "torchtext":
        return load_multi30k_torchtext(
            root=root, split=split, language_pair=language_pair
        )
    if backend != "auto":
        raise ValueError(
            f"Unsupported backend {backend!r}; expected 'auto', 'hf', or 'torchtext'."
        )

    try:
        import datasets as _hf_datasets  # noqa: F401
    except ImportError:
        has_hf = False
    else:
        has_hf = True

    if has_hf:
        return load_multi30k_hf(language_pair=language_pair, split=split)
    return load_multi30k_torchtext(
        root=root, split=split, language_pair=language_pair
    )
