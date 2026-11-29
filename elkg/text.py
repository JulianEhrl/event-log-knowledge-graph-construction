"""Numbers, sizes, durations, dates and lists as every message writes them.

One place for the formats, so that the GUI, the CLI, the reports and the
backend messages agree: a comma between thousands (262,200), a decimal point
(4.4 s), byte sizes in SI units (221.7 MB) and dates in words
(25 September 2013), which read the same whichever order of day and month a
reader is used to. Standard library only.
"""

from __future__ import annotations

import datetime
from typing import Optional, Sequence

#: The month names of :func:`date_words`.
MONTHS = (
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
)


def count(n: int) -> str:
    """A whole number with a comma between thousands: ``262,200``."""
    return f"{int(n):,}"


def decimal(value: float, places: int = 1) -> str:
    """A number with ``places`` decimals and a comma between thousands: ``2,140.0``."""
    return f"{value:,.{places}f}"


def percent(share: float, places: int = 1) -> str:
    """A share between 0 and 1 as a percentage: ``8.3%``."""
    return f"{share * 100:.{places}f}%"


def seconds(value: float) -> str:
    """A duration with one decimal: ``4.4 s``."""
    return f"{decimal(value)} s"


def about(n: int) -> str:
    """A count rounded the way an estimate is meant: ``2.9 million``,
    ``227,000``, ``41,000``, ``430``. From 100,000 on in whole thousands, so
    that it names the same number as :func:`about_short` beside it
    (``227 k``); two digits there gave ``230,000``."""
    n = int(n)
    if n >= 1_000_000:
        return f"{decimal(n / 1e6)} million"
    if n >= 100_000:
        return count(round(n, -3))
    if n >= 100:
        return count(round(n, 2 - len(str(n))))
    return count(n)


def about_short(n: int) -> str:
    """:func:`about` for a narrow label: ``2.9 M``, ``41 k``, ``5.4 k``, ``430``."""
    n = int(n)
    if n >= 1_000_000:
        return f"{decimal(n / 1e6)} M"
    if n >= 10_000:
        return f"{round(n / 1e3):,} k"
    if n >= 1_000:
        return f"{decimal(round(n, -2) / 1e3)} k"
    return about(n)


def gigabytes(n_bytes: float) -> str:
    """A memory or disk figure: ``~5.0 GB``, and ``~20.0 MB`` for small
    ones, which one decimal of a gigabyte would show as 0.0."""
    if n_bytes < 0.1e9:
        return f"~{byte_size(int(n_bytes))}"
    return f"~{decimal(n_bytes / 1e9)} GB"


def memory_size(n_bytes: int) -> str:
    """The memory of a machine as its maker states it: ``8 GB`` for 8 GiB,
    which SI gigabytes would show as 8.6 GB. Above 10 GB in whole gigabytes,
    below with one decimal where it has one (``1.5 GB`` in a container)."""
    amount = n_bytes / 2**30
    if amount >= 10 or abs(amount - round(amount)) < 0.05:
        return f"{round(amount):,} GB"
    return f"{decimal(amount)} GB"


def byte_size(n_bytes: int) -> str:
    """A byte count with one decimal in SI units: ``221.7 MB``, ``512 B``."""
    amount = float(n_bytes)
    for unit in ("B", "KB", "MB"):
        if amount < 1000.0:
            break
        amount /= 1000.0
    else:
        unit = "GB"
    if unit == "B":
        return f"{int(amount)} B"
    return f"{amount:.1f} {unit}"


def plural(n: int, one: str, many: Optional[str] = None) -> str:
    """A count with its noun: ``1 event``, ``2 events``, ``3 cases``.

    ``many`` defaults to ``one`` with an ``s``.
    """
    return f"{count(n)} {one if n == 1 else (many or one + 's')}"


def listing(items: Sequence[str], conjunction: str = "and") -> str:
    """Items as a sentence lists them: ``a``, ``a and b``, ``a, b and c``."""
    items = list(items)
    if len(items) <= 1:
        return "".join(items)
    return f"{', '.join(items[:-1])} {conjunction} {items[-1]}"


def date_words(moment: datetime.date) -> str:
    """A date in words, day first: ``25 September 2013``."""
    return f"{moment.day} {MONTHS[moment.month - 1]} {moment.year}"


def clock_time(moment: datetime.datetime) -> str:
    """A point in time to the second, with its zone where it has one:
    ``2011-10-01 10:08:46 UTC``. Without the zone, a time read as UTC from a
    file that writes ``12:08:46+02:00`` looked like a different time."""
    text = moment.strftime("%Y-%m-%d %H:%M:%S")
    zone = moment.tzname() if moment.tzinfo is not None else None
    return f"{text} {zone}" if zone else text
