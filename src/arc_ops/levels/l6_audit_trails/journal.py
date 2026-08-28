"""The log itself: an append-only journal, a hash chain, and what neither proves.

A tamper-evident audit log is the part of this level everybody already builds,
and it works. Every entry carries the hash of the one before it, so editing any
field of any entry breaks the chain at that entry and the break is found by
recomputation rather than by trust.

It is also the part that gets mistaken for completeness, and it is not
completeness. Three failure modes, and the chain sees one and a half of them:

1. **an edited entry** -- caught, every time, at the entry that was edited.
2. **an entry deleted from the middle** -- caught, because the next entry's
   ``prev`` no longer matches. But delete the LAST entry and nothing follows it
   to disagree: a hash chain cannot detect truncation of its own tail.
3. **an entry that was never written at all** -- not caught, ever, by any
   number of hashes. There is no gap in a chain of the things that exist.

Failure mode 3 is what a per-record size cap produces on this level (see
``on_overflow = drop_record`` in :mod:`.recorder`), and it is why every entry
here also carries a ``stamp``: a counter the *emitter* increments for every
step it considered, whether or not a record came out. A gap in the stamps finds
every omission and every tail truncation. It is one integer, it costs four
bytes, and :func:`chain_stats` prices both checks side by side rather than
asserting which is better.

:data:`Journal.write` is the only method in this package that appends anything
to a log, and :func:`~.recorder.one_record` parses the package to prove there
is exactly one call site on it.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Optional, Sequence

from ..l0_idempotency.keys import fnv1a64

#: The hash the first entry chains from. Written down so the chain has a root a
#: verifier can start at rather than a special case it has to know about.
GENESIS = "0" * 16


def canonical(fields: Mapping[str, Any]) -> str:
    """One string per record, key-sorted, so two equal records hash the same.

    Deliberately small: the record is a flat mapping of scalars and tuples of
    scalars, so a sorted ``k=v`` join is enough and there is no serialiser
    dependency to disagree with the browser port.
    """
    parts = []
    for key in sorted(fields):
        value = fields[key]
        if isinstance(value, (tuple, list)):
            rendered = ",".join(str(v) for v in value)
        elif value is None:
            rendered = ""
        elif value is True:
            rendered = "true"
        elif value is False:
            rendered = "false"
        else:
            rendered = str(value)
        parts.append("%s=%s" % (key, rendered))
    return "|".join(parts)


def link(previous: str, body: str) -> str:
    """The chain step. Sixteen hex characters, from L0's real FNV-1a."""
    return fnv1a64(previous + ">" + body)


@dataclass(frozen=True)
class Entry:
    """One line of the log."""

    stamp: int
    body: str
    size: int
    prev: str
    digest: str
    values: tuple[tuple[str, str], ...] = field(default_factory=tuple)

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(name for name, _v in self.values)

    def as_dict(self) -> dict:
        return {
            "stamp": self.stamp,
            "size": self.size,
            "prev": self.prev,
            "digest": self.digest,
            "fields": list(self.names),
        }


class Journal:
    """Append-only, hash-chained, and stamped by whoever is emitting into it."""

    def __init__(self) -> None:
        self.entries: list[Entry] = []
        self.considered = 0

    #: The one pen. Nothing else in this package appends to a log.
    def write(self, stamp: int, values: Mapping[str, Any], size: int) -> Entry:
        body = canonical(values)
        previous = self.entries[-1].digest if self.entries else GENESIS
        entry = Entry(
            stamp=stamp,
            body=body,
            size=size,
            prev=previous,
            digest=link(previous, body),
            values=tuple((k, str(values[k])) for k in sorted(values)),
        )
        self.entries.append(entry)
        return entry

    def __len__(self) -> int:
        return len(self.entries)

    @property
    def bytes_written(self) -> int:
        return sum(e.size for e in self.entries)

    def verify_chain(self, entries: Optional[Sequence[Entry]] = None) -> dict:
        """Recompute every link. Returns where it first disagrees, or -1."""
        rows = list(self.entries if entries is None else entries)
        previous = GENESIS
        for index, entry in enumerate(rows):
            if entry.prev != previous or entry.digest != link(entry.prev, entry.body):
                return {"ok": False, "first_bad": index, "entries": len(rows)}
            previous = entry.digest
        return {"ok": True, "first_bad": -1, "entries": len(rows)}

    def missing_stamps(self, total: Optional[int] = None,
                       entries: Optional[Sequence[Entry]] = None) -> tuple[int, ...]:
        """Which of the emitter's stamps never made it into the log."""
        rows = list(self.entries if entries is None else entries)
        expected = self.considered if total is None else total
        seen = {e.stamp for e in rows}
        return tuple(i for i in range(expected) if i not in seen)

    def stats(self) -> dict:
        chain = self.verify_chain()
        return {
            "entries": len(self.entries),
            "considered": self.considered,
            "bytes": self.bytes_written,
            "chain_ok": chain["ok"],
            "missing_stamps": len(self.missing_stamps()),
            "head": self.entries[-1].digest if self.entries else GENESIS,
        }


def edited(entries: Sequence[Entry], index: int, suffix: str = "!") -> list[Entry]:
    """The same log with one entry's body altered and its hash left alone.

    What an editor does to a log file. The chain is expected to notice.
    """
    rows = list(entries)
    target = rows[index]
    rows[index] = Entry(stamp=target.stamp, body=target.body + suffix,
                        size=target.size, prev=target.prev, digest=target.digest,
                        values=target.values)
    return rows


def deleted(entries: Sequence[Entry], index: int) -> list[Entry]:
    """The same log with one entry removed. Middle: caught. Tail: not."""
    rows = list(entries)
    del rows[index]
    return rows


def chain_stats(journal: Journal, omissions: int = 0) -> dict:
    """Price the two checks against all three failure modes.

    Every position is tried rather than sampled, so "caught 23 of 24" is a
    count and not an estimate.
    """
    rows = list(journal.entries)
    total = len(rows)
    if total < 2:
        raise ValueError("a chain of one entry cannot be broken in the middle")

    edits_caught = 0
    for index in range(total):
        if not journal.verify_chain(edited(rows, index))["ok"]:
            edits_caught += 1

    deletes_caught = 0
    tail_caught = 0
    for index in range(total):
        broken = journal.verify_chain(deleted(rows, index))["ok"] is False
        if broken:
            deletes_caught += 1
            if index == total - 1:
                tail_caught += 1

    stamp_deletes_caught = 0
    for index in range(total):
        remaining = deleted(rows, index)
        if journal.missing_stamps(journal.considered, remaining):
            stamp_deletes_caught += 1

    return {
        "entries": total,
        "considered": journal.considered,
        "chain_verifies": journal.verify_chain()["ok"],
        "edits_tried": total,
        "edits_caught_by_the_chain": edits_caught,
        "edit_detection_rate": edits_caught / float(total),
        "deletions_tried": total,
        "deletions_caught_by_the_chain": deletes_caught,
        "deletion_detection_rate": deletes_caught / float(total),
        "tail_deletion_caught_by_the_chain": tail_caught == 1,
        "deletions_caught_by_the_stamp": stamp_deletes_caught,
        "stamp_deletion_detection_rate": stamp_deletes_caught / float(total),
        "omissions": omissions,
        "omissions_caught_by_the_chain": 0,
        "omissions_caught_by_the_stamp": len(journal.missing_stamps()),
        "the_chain_catches_every_edit": edits_caught == total,
        "the_chain_catches_no_omission": True,
        "the_chain_cannot_see_its_own_tail": tail_caught == 0,
        "the_stamp_costs_bytes": 4,
    }


__all__ = [
    "GENESIS",
    "canonical",
    "link",
    "Entry",
    "Journal",
    "edited",
    "deleted",
    "chain_stats",
]
