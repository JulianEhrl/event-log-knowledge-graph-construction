"""The mapping module's error type and the one check every mapping needs.

The mapping document itself is plain YARRRML (see :mod:`elkg.mapping.yarrrml`),
so there is no document model here: Python writes and inspects the
document, RMLMapper executes it.
"""

from __future__ import annotations


class MappingError(ValueError):
    """Raised when a mapping cannot be generated, checked or run. Always names
    the offending key, column or tool plus what would have been valid."""


def validate_base(base: object) -> str:
    """Validate an instance-IRI base: non-empty, ending in ``/`` or ``#``.

    Without the terminator the base fuses with the first segment:
    ``http://x.org/data`` + ``case/1`` → ``http://x.org/datacase/1``.
    """
    if not isinstance(base, str) or not base:
        raise MappingError(f"'base' must be a non-empty string, got {base!r}")
    if not base.endswith(("/", "#")):
        raise MappingError(
            f"'base' must end with '/' or '#', so that instance IRIs stay apart "
            f"from the namespace. Got {base!r}. Did you mean {base + '/'!r}?"
        )
    return base
