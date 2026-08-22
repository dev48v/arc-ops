"""The config reader, the nine specs, and the placeholders that refuse."""

from __future__ import annotations

import pytest

from arc_ops import __version__
from arc_ops.cli import main as cli_main
from arc_ops.config import DEFAULT_PATH, ConfigError, load, loads
from arc_ops.levels import LevelNotBuilt
from arc_ops.levels.l0_idempotency.store import (
    MemoryIdempotencyStore,
    SqliteIdempotencyStore,
    UnsafeIdempotencyStore,
)
from arc_ops.registry import LEVELS, build, build_l0_store, built_levels, spec_for


def test_arc_ops_has_exactly_nine_levels_numbered_zero_to_eight():
    assert len(LEVELS) == 9
    assert [s.index for s in LEVELS] == list(range(9))
    assert len({s.slug for s in LEVELS}) == 9


def test_exactly_one_level_is_built_today():
    assert [s.index for s in built_levels()] == [0]
    assert spec_for(0).title == "Idempotency"


def test_every_level_declares_a_control_and_a_teaser():
    for spec in LEVELS:
        assert spec.control, "L%d has no control" % spec.index
        assert spec.teaser and spec.question


def test_no_level_strays_into_arc_rector_territory():
    """Arc Rector already owns evaluation, retrieval, embeddings, guardrails."""
    forbidden = ("evaluation", "embedding", "vector", "rerank", "retrieval", "guardrail")
    for spec in LEVELS:
        blob = (spec.title + " " + spec.question + " " + spec.teaser).lower()
        for word in forbidden:
            assert word not in blob, "L%d drifted onto Arc Rector L1: %r" % (spec.index, word)


def test_the_shipped_config_parses_and_names_all_nine_levels():
    cfg = load(DEFAULT_PATH)
    for spec in LEVELS:
        key = "l%d_%s" % (spec.index, spec.slug.replace("-", "_"))
        assert key in cfg, "config.yaml does not mention %s" % key
        assert cfg[key]["use"] in spec.options


def test_the_config_reader_handles_the_subset_it_promises():
    cfg = loads(
        "a:\n"
        "  b: 1\n"
        "  c: 2.5\n"
        "  d: true\n"
        "  e: null\n"
        "  f: [x, y]\n"
        '  g: ":memory:"\n'
        "  h: {}\n"
    )
    assert cfg["a"] == {
        "b": 1,
        "c": 2.5,
        "d": True,
        "e": None,
        "f": ["x", "y"],
        "g": ":memory:",
        "h": {},
    }


def test_the_config_reader_refuses_rather_than_guesses():
    with pytest.raises(ConfigError):
        loads("this line has no colon\n")
    with pytest.raises(ConfigError):
        loads("a:\n\tb: 1\n")


def test_the_window_has_no_default_anywhere_in_the_stack():
    with pytest.raises(KeyError):
        build_l0_store({"l0_idempotency": {"use": "memory", "settings": {}}})


def test_the_config_can_select_every_store_including_the_broken_one():
    def store(use, settings=None):
        return build_l0_store(
            {"l0_idempotency": {"use": use, "settings": dict({"window_seconds": 60}, **(settings or {}))}}
        )

    assert isinstance(store("memory"), MemoryIdempotencyStore)
    assert isinstance(store("sqlite"), SqliteIdempotencyStore)
    assert isinstance(store("unsafe"), UnsafeIdempotencyStore)
    assert store("memory").window_seconds == 60.0


def test_an_unknown_store_name_is_an_error_not_a_fallback():
    with pytest.raises(KeyError):
        build_l0_store({"l0_idempotency": {"use": "redis", "settings": {"window_seconds": 1}}})


@pytest.mark.parametrize("index", [1, 2, 3, 4, 5, 6, 7, 8])
def test_every_unbuilt_level_raises_rather_than_no_ops(index):
    with pytest.raises(LevelNotBuilt):
        build(index, load(DEFAULT_PATH))
    module = __import__(spec_for(index).module, fromlist=["SPEC", "build"])
    assert module.SPEC.built is False
    with pytest.raises(LevelNotBuilt):
        module.build()


def test_asking_for_a_tenth_level_is_an_error():
    with pytest.raises(KeyError):
        spec_for(9)


def test_the_cli_lists_levels_and_prints_the_config(capsys):
    assert cli_main(["levels"]) == 0
    out = capsys.readouterr().out
    assert out.count("[planned]") == 8 and out.count("[built]") == 1
    assert cli_main(["config"]) == 0
    assert "MemoryIdempotencyStore" in capsys.readouterr().out


def test_the_package_declares_a_version():
    assert __version__.count(".") == 2
