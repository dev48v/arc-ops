"""The canonical form and the four key strategies."""

from __future__ import annotations

import json
import unicodedata

import pytest

from arc_ops.levels.l0_idempotency.keys import (
    Intent,
    canonical,
    canonical_naive,
    fnv1a64,
    intent_from_request,
    intent_key,
    naive_canonical_key,
    nfc,
    normalise_money,
    payload_key,
    payload_key_sorted,
    sha256_hex,
)


def req(**kw):
    base = {"operation": "charge", "resource": "acct:a/invoice:1", "actor": "agent", "payload": {}}
    base.update(kw)
    return base


# ------------------------------------------------------------------ canonical
def test_canonical_is_order_independent_for_mappings():
    assert canonical({"a": 1, "b": 2}) == canonical({"b": 2, "a": 1})


def test_canonical_is_order_dependent_for_lists():
    assert canonical([1, 2]) != canonical([2, 1])


def test_canonical_separates_the_four_ways_to_write_one():
    forms = {canonical(1), canonical(1.0), canonical("1"), canonical(True)}
    assert len(forms) == 4, "a type collapsed: %s" % forms


def test_canonical_length_prefix_blocks_delimiter_injection():
    # Without the length prefix these two encode to the same string.
    a = {"note": "x", "tag": "y"}
    b = {"note=x,tag": "y"}
    assert canonical_naive(a) == canonical_naive(b), "the control stopped being a control"
    assert canonical(a) != canonical(b)


def test_canonical_refuses_what_it_cannot_encode():
    with pytest.raises(TypeError):
        canonical(object())


def test_canonical_is_stable_across_calls_and_nesting():
    value = {"m": {"z": [1, {"q": None}], "a": 2.5}, "s": {"x", "y"}}
    assert canonical(value) == canonical(value)
    assert canonical(value).startswith("d{")


# ----------------------------------------------------------------- fnv / sha
def test_fnv1a64_offset_basis_and_one_step():
    assert fnv1a64("") == "cbf29ce484222325"
    step = ((0xCBF29CE484222325 ^ 97) * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    assert fnv1a64("a") == format(step, "016x")


def test_fnv1a64_is_pinned_so_the_browser_port_cannot_drift():
    # These exact values are asserted again by the JS engine on the level page.
    assert fnv1a64("arc-ops") == "74731a27c4afca62"
    assert fnv1a64("charge") == "26c6cf03380bb6b1"
    assert len(fnv1a64("anything")) == 16


def test_sha256_hex_is_the_real_hash():
    assert len(sha256_hex("x")) == 64
    assert sha256_hex("x") != sha256_hex("y")


# ------------------------------------------------------------- normalisation
def test_normalise_money_collapses_three_spellings():
    assert normalise_money({"amount_cents": 4200}) == {"amount_cents": 4200}
    assert normalise_money({"amount": 42.0}) == {"amount_cents": 4200}
    assert normalise_money({"amount": "42.00"}) == {"amount_cents": 4200}
    assert normalise_money({"amount": "42.5"}) == {"amount_cents": 4250}


def test_normalise_money_leaves_unrelated_params_alone():
    assert normalise_money({"currency": "USD"}) == {"currency": "USD"}


def test_nfc_folds_the_two_spellings_of_one_accent():
    composed, decomposed = "café", "café"
    assert composed != decomposed
    assert nfc(composed) == nfc(decomposed) == unicodedata.normalize("NFC", composed)
    assert nfc({"a": [decomposed]}) == {"a": [composed]}


# ------------------------------------------------------------------- intents
def test_intent_drops_volatile_fields_but_keeps_real_ones():
    intent = intent_from_request(
        req(payload={"amount_cents": 1, "client_request_id": "x", "memo": "m"})
    )
    assert "client_request_id" not in intent.params
    assert intent.params["memo"] == "m"


def test_intent_carries_the_resource_the_body_never_sees():
    a = intent_from_request(req(resource="acct:a/invoice:1", payload={"amount_cents": 1}))
    b = intent_from_request(req(resource="acct:b/invoice:2", payload={"amount_cents": 1}))
    assert json.dumps(a.as_dict()["params"]) == json.dumps(b.as_dict()["params"])
    assert a.canonical() != b.canonical()


def test_intent_key_is_scoped_so_two_tenants_cannot_collide():
    request = req(payload={"amount_cents": 1})
    assert intent_key(request, scope="tenant-a") != intent_key(request, scope="tenant-b")


def test_intent_key_accepts_a_pluggable_hash():
    request = req(payload={"amount_cents": 1})
    assert len(intent_key(request)) == 64
    assert len(intent_key(request, hash_fn=fnv1a64)) == 16


def test_intent_equality_is_structural():
    a = Intent("charge", "r", {"x": 1})
    b = Intent("charge", "r", {"x": 1})
    assert a.canonical() == b.canonical()


# ------------------------------------------------------------------ controls
def test_payload_key_is_broken_by_key_order():
    a = req(payload={"amount_cents": 1, "currency": "USD"})
    b = req(payload={"currency": "USD", "amount_cents": 1})
    assert payload_key(a) != payload_key(b)
    assert payload_key_sorted(a) == payload_key_sorted(b)
    assert intent_key(a) == intent_key(b)


def test_both_payload_keys_collide_across_different_resources():
    a = req(resource="acct:alice/invoice:1", payload={"amount_cents": 4200})
    b = req(resource="acct:bob/invoice:9", payload={"amount_cents": 4200})
    assert payload_key(a) == payload_key(b), "the control stopped failing"
    assert payload_key_sorted(a) == payload_key_sorted(b)
    assert intent_key(a) != intent_key(b)


def test_payload_key_is_broken_by_a_stamped_request_id():
    a = req(payload={"amount_cents": 1, "client_request_id": "one"})
    b = req(payload={"amount_cents": 1, "client_request_id": "two"})
    assert payload_key_sorted(a) != payload_key_sorted(b)
    assert intent_key(a) == intent_key(b)


def test_naive_canonical_key_collides_where_the_typed_one_does_not():
    a = req(payload={"tags": ["vip", "eu"]})
    b = req(payload={"tags": "vip,eu"})
    assert naive_canonical_key(a) == naive_canonical_key(b)
    assert intent_key(a) != intent_key(b)
