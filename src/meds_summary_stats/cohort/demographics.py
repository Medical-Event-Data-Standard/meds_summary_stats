r"""Demographic categories from a mapping of dataset codes.

MEDS has no standard code for sex or any other demographic, so a mapping says which codes mean
which category. Only the attribute and category *names* ever reach the output; the codes and
patterns themselves do not.

A category is given the way an ACES predicate gives a code: a literal, a list of literals,
``{regex: ...}`` or ``{any: [...]}``, optionally under a ``code:`` key so a predicate can be pasted
in as it is.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import TYPE_CHECKING, Any

import polars as pl

from ..config import OTHER

if TYPE_CHECKING:
    from collections.abc import Mapping

#: The sex predicates MEDS-DEV tasks use (``patient_demographics`` in, for example, its
#: ``prostate_cancer_1825d`` and ``breast_cancer_1825d`` tasks), applied when no mapping is given.
DEFAULT_DEMOGRAPHICS: dict[str, dict[str, Any]] = {
    "sex": {
        "female": {"code": {"regex": "^(GENDER|SEX)//(F|FEMALE|Female|female)$"}},
        "male": {"code": {"regex": "^(GENDER|SEX)//(M|MALE|Male|male)$"}},
    }
}


@dataclasses.dataclass(frozen=True)
class CodeMatcher:
    """The codes that assign one category: exact strings, regular expressions, or both."""

    codes: tuple[str, ...] = ()
    patterns: tuple[str, ...] = ()

    def expr(self) -> pl.Expr:
        """A boolean expression over a ``code`` column."""
        tests = [pl.col("code").is_in(list(self.codes))] if self.codes else []
        tests += [pl.col("code").str.contains(pattern) for pattern in self.patterns]
        return pl.any_horizontal(tests)


#: attribute -> category -> the codes that assign it.
Demographics = dict[str, dict[str, CodeMatcher]]


def _matcher(spec: Any, where: str) -> CodeMatcher:
    if isinstance(spec, CodeMatcher):  # already canonical, so validation can be applied twice
        return spec
    if isinstance(spec, dict) and set(spec) == {"code"}:
        spec = spec["code"]
    if isinstance(spec, str):
        return CodeMatcher(codes=(spec,))
    if isinstance(spec, dict) and set(spec) == {"regex"} and isinstance(spec["regex"], str):
        try:
            pl.Series([""], dtype=pl.String).str.contains(spec["regex"])
        except pl.exceptions.ComputeError as e:
            raise ValueError(f"{where} has an invalid regular expression") from e
        return CodeMatcher(patterns=(spec["regex"],))
    if isinstance(spec, dict) and set(spec) == {"any"}:
        spec = spec["any"]
    if isinstance(spec, list | tuple) and spec and all(isinstance(c, str) for c in spec):
        return CodeMatcher(codes=tuple(spec))
    raise ValueError(f"{where} must be a code, a list of codes, {{regex: ...}} or {{any: [...]}}")


def validate_demographics(mapping: Mapping[str, Any]) -> Demographics:
    """Checks a mapping's shape and returns it in canonical form.

    Examples:
        >>> validate_demographics({"sex": {"F": ["GENDER//F"], "M": "GENDER//M"}})
        {'sex': {'F': CodeMatcher(codes=('GENDER//F',), patterns=()),
                 'M': CodeMatcher(codes=('GENDER//M',), patterns=())}}

        An ACES predicate can be pasted in unchanged:

        >>> validate_demographics({"sex": {"male": {"code": {"regex": "^SEX//(M|MALE)$"}}}})
        {'sex': {'male': CodeMatcher(codes=(), patterns=('^SEX//(M|MALE)$',))}}

        So can an ACES ``any`` of literal codes:

        >>> validate_demographics({"sex": {"F": {"any": ["G//F", "G//W"]}}})
        {'sex': {'F': CodeMatcher(codes=('G//F', 'G//W'), patterns=())}}

        A literal code may assign only one category of an attribute:

        >>> validate_demographics({"sex": {"F": ["G//F", "G//X"], "M": ["G//X"]}})
        Traceback (most recent call last):
            ...
        ValueError: demographics.sex: a code is listed under both 'F' and 'M'

        Names in angle brackets are reserved for the rollups the tool writes itself:

        >>> validate_demographics({"sex": {"<other>": ["G//U"]}})
        Traceback (most recent call last):
            ...
        ValueError: demographics.sex: category name '<other>' is reserved
        >>> validate_demographics(["sex"])
        Traceback (most recent call last):
            ...
        ValueError: demographics must map attribute names to categories
        >>> validate_demographics({"sex": ["G//F"]})
        Traceback (most recent call last):
            ...
        ValueError: demographics.sex must map category names to codes
        >>> validate_demographics({"sex": {"F": []}})
        Traceback (most recent call last):
            ...
        ValueError: demographics.sex.F must be a code, a list of codes, {regex: ...} or {any: [...]}
        >>> validate_demographics({"sex": {"F": {"regex": "("}}})
        Traceback (most recent call last):
            ...
        ValueError: demographics.sex.F has an invalid regular expression
    """
    if not isinstance(mapping, dict):
        raise ValueError("demographics must map attribute names to categories")
    out: Demographics = {}
    for attribute, categories in mapping.items():
        where = f"demographics.{attribute}"
        if not isinstance(categories, dict) or not categories:
            raise ValueError(f"{where} must map category names to codes")
        owner: dict[str, str] = {}
        out[str(attribute)] = {}
        for category, spec in categories.items():
            category = str(category)
            if category.startswith("<"):
                raise ValueError(f"{where}: category name {category!r} is reserved")
            matcher = _matcher(spec, f"{where}.{category}")
            for code in matcher.codes:
                if owner.setdefault(code, category) != category:
                    # The code itself is deliberately left out of the message: errors get logged.
                    raise ValueError(f"{where}: a code is listed under both {owner[code]!r} and {category!r}")
            out[str(attribute)][category] = matcher
    return out


def load_demographics(path: str | Path) -> Demographics:
    r"""Reads a mapping from YAML: ``{attribute: {category: codes}}``.

    Examples:
        >>> import tempfile
        >>> with tempfile.TemporaryDirectory() as d:
        ...     fp = Path(d) / "demographics.yaml"
        ...     _ = fp.write_text("sex:\n  F: [GENDER//F]\n  M: {regex: '^GENDER//M'}\n")
        ...     load_demographics(fp)
        {'sex': {'F': CodeMatcher(codes=('GENDER//F',), patterns=()),
                 'M': CodeMatcher(codes=(), patterns=('^GENDER//M',))}}
    """
    import yaml

    return validate_demographics(yaml.safe_load(Path(path).read_text()))


def any_mapped(mapping: Demographics) -> pl.Expr:
    """Whether a ``code`` is mentioned by any category, for filtering the data scan."""
    return pl.any_horizontal(
        [matcher.expr() for categories in mapping.values() for matcher in categories.values()]
    )


def assign_categories(subject_codes: pl.DataFrame, mapping: Demographics) -> pl.DataFrame:
    """One row per (subject, attribute) that has a mapped code, with the category it assigns.

    A subject whose codes assign two different categories of one attribute is put in ``<other>``
    instead of being counted twice or assigned arbitrarily. Subjects with no mapped code have no
    row; the caller pools them into ``<other>`` as well.

    Examples:
        >>> mapping = validate_demographics(DEFAULT_DEMOGRAPHICS)
        >>> codes = pl.DataFrame({
        ...     "subject_id": [1, 1, 2, 3, 3, 4, 5],
        ...     "code": ["GENDER//F", "SEX//female", "SEX//MALE", "GENDER//F", "GENDER//M", "LAB//A",
        ...              "GENDER//FX"],
        ... })
        >>> assign_categories(codes, mapping).sort("subject_id").rows()
        [(1, 'sex', 'female'), (2, 'sex', 'male'), (3, 'sex', '<other>')]

        With no attributes mapped, nobody is assigned anything:

        >>> assign_categories(codes, {}).rows()
        []
    """
    schema = {"subject_id": subject_codes.schema["subject_id"], "attribute": pl.String, "category": pl.String}
    parts = [
        subject_codes.filter(matcher.expr()).select(
            "subject_id", pl.lit(attribute).alias("attribute"), pl.lit(category).alias("category")
        )
        for attribute, categories in mapping.items()
        for category, matcher in categories.items()
    ]
    if not parts:
        return pl.DataFrame(schema=schema)
    return (
        pl.concat(parts)
        .group_by("subject_id", "attribute")
        .agg(pl.col("category").n_unique().alias("n"), pl.col("category").first())
        .select(
            "subject_id",
            "attribute",
            pl.when(pl.col("n") == 1).then(pl.col("category")).otherwise(pl.lit(OTHER)).alias("category"),
        )
    )
