"""What every ``AuthStore`` backend must guarantee.

``admit`` forgets buckets whose window started more than an hour ago, so
every window used here stays within 3600 seconds; the production callers in
``AuthService._admit`` use 60 and 300.
"""

from __future__ import annotations

import pytest

from agent.auth import AccountExists, User
from contract_support import known_divergence, race

FAR = 10_000_000.0


def _user(store, name: str, user_id: str = "") -> User:
    user = User(user_id or f"id-{name}", name, "hash", 1.0)
    store.create_user(user)
    return user


def _resolvable(store, tokens, now: float) -> list:
    return [token for token in tokens if store.resolve_session(token, now) is not None]


# -- accounts -----------------------------------------------------------------

def test_created_user_is_found_by_username(open_auth):
    store = open_auth()
    user = _user(store, "alice")
    assert store.find_user("alice") == user
    assert store.find_user("nobody") is None


@pytest.mark.parametrize("clash", ["username", "user_id"])
def test_username_and_user_id_are_both_unique(open_auth, clash):
    store = open_auth()
    _user(store, "alice", "u1")
    duplicate = User("u2", "alice", "h", 2.0) if clash == "username" else User("u1", "bob", "h", 2.0)
    with pytest.raises(AccountExists):
        store.create_user(duplicate)


def test_concurrent_registration_of_one_name_admits_exactly_one(open_auth):
    handles = [open_auth() for _ in range(8)]
    results = race(8, lambda i: handles[i].create_user(User(f"u{i}", "alice", "h", 1.0)))
    assert sum(result is None for result in results) == 1
    assert all(isinstance(result, AccountExists) for result in results if result is not None)


# -- sessions -----------------------------------------------------------------

def test_session_resolves_until_it_expires_or_is_revoked(open_auth):
    store = open_auth()
    user = _user(store, "alice")
    store.save_session("t1", user.user_id, expires_at=100.0, now=10.0)
    store.save_session("t2", user.user_id, expires_at=100.0, now=10.0)
    assert store.resolve_session("t1", 99.0) == user
    assert store.resolve_session("t1", 100.0) is None  # expiry is exclusive
    store.revoke_session("t2")
    assert store.resolve_session("t2", 50.0) is None
    assert store.resolve_session("unknown", 50.0) is None


def test_a_user_keeps_only_the_five_newest_sessions(open_auth):
    store = open_auth()
    alice, bob = _user(store, "alice"), _user(store, "bob")
    store.save_session("bob-1", bob.user_id, FAR, now=0.5)
    tokens = [f"a{i}" for i in range(1, 8)]
    for i, token in enumerate(tokens, start=1):
        store.save_session(token, alice.user_id, FAR, now=float(i))
    assert _resolvable(store, tokens, 8.0) == tokens[2:]
    assert store.resolve_session("bob-1", 8.0) == bob  # the cap is per user


def test_concurrent_logins_still_respect_the_session_cap(open_auth):
    setup = open_auth()
    alice = _user(setup, "alice")
    handles = [open_auth() for _ in range(10)]
    tokens = [f"t{i:02d}" for i in range(10)]
    results = race(10, lambda i: handles[i].save_session(tokens[i], alice.user_id, FAR, now=5.0))
    assert results == [None] * 10
    assert len(_resolvable(setup, tokens, 6.0)) == 5


def test_session_for_an_unknown_user_is_rejected(open_auth):
    # The exception type differs today (ValueError in memory, IntegrityError
    # from the SQLite foreign key); the contract is only that nothing is saved.
    store = open_auth()
    with pytest.raises(Exception):
        store.save_session("t1", "ghost", FAR, now=1.0)
    assert store.resolve_session("t1", 2.0) is None


# -- rate limiting ------------------------------------------------------------

def test_admit_allows_up_to_the_limit_then_resets_after_the_window(open_auth):
    store = open_auth()
    bucket = [("login:ip", 3, 60.0)]
    assert [store.admit(bucket, now=100.0 + i) for i in range(4)] == [True, True, True, False]
    assert store.admit(bucket, now=160.0) is True  # window opened at 100


def test_a_rejected_admit_consumes_no_bucket(open_auth):
    store = open_auth()
    wide, narrow = ("login:global", 5, 60.0), ("login:name", 1, 60.0)
    assert store.admit([wide, narrow], now=1.0) is True
    assert store.admit([wide, narrow], now=2.0) is False
    # Had the rejected call counted against `wide`, only three would remain.
    assert [store.admit([wide], now=3.0) for _ in range(5)] == [True] * 4 + [False]


def test_concurrent_admits_never_exceed_the_limit(open_auth):
    handles = [open_auth() for _ in range(20)]
    results = race(20, lambda i: handles[i].admit([("login:global", 7, 60.0)], now=50.0))
    assert results.count(True) == 7
    assert results.count(False) == 13


# -- resource ownership -------------------------------------------------------

def test_resource_ownership_is_first_claim_wins_and_idempotent(open_auth):
    store = open_auth()
    alice, bob = _user(store, "alice"), _user(store, "bob")
    assert store.resource_owner("run", "r1") is None
    store.own_resource("run", "r1", alice.user_id)
    store.own_resource("run", "r1", alice.user_id)
    with pytest.raises(ValueError):
        store.own_resource("run", "r1", bob.user_id)
    assert store.resource_owner("run", "r1") == alice.user_id
    store.own_resource("conversation", "r1", bob.user_id)  # kinds are separate namespaces
    assert store.resource_owner("conversation", "r1") == bob.user_id


def test_concurrent_claims_on_one_resource_have_exactly_one_owner(open_auth):
    setup = open_auth()
    users = [_user(setup, f"user{i}") for i in range(8)]
    handles = [open_auth() for _ in range(8)]
    results = race(8, lambda i: handles[i].own_resource("run", "r1", users[i].user_id))
    winners = [i for i, result in enumerate(results) if result is None]
    assert len(winners) == 1
    assert all(isinstance(result, ValueError) for result in results if result is not None)
    assert setup.resource_owner("run", "r1") == users[winners[0]].user_id


def test_resource_cannot_be_owned_by_an_unknown_user(open_auth, request):
    known_divergence(
        request, open_auth, "memory",
        "InMemoryAuthStore does not check that the owner exists; unreachable from "
        "the server today, which only passes authenticated users.",
    )
    store = open_auth()
    with pytest.raises(Exception):
        store.own_resource("run", "r1", "ghost")
