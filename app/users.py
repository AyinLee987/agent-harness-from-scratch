"""Provision local accounts without exposing administrative account creation over HTTP."""

from __future__ import annotations

import argparse
import getpass
import os
from typing import Optional, Sequence

from dotenv import load_dotenv

from agent.auth import AuthService, SQLiteAuthStore


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Create a local account. Passwords are read without terminal echo.")
    parser.add_argument("username")
    args = parser.parse_args(argv)
    load_dotenv()
    password = getpass.getpass("Password (12-128 characters): ")
    if password != getpass.getpass("Confirm password: "):
        parser.error("Passwords do not match.")
    store = SQLiteAuthStore(os.getenv("AUTH_DB_PATH", "data/auth.sqlite"))
    try:
        user = AuthService(store).provision(args.username, password)
        print("Created account: " + user.username + " (" + user.user_id + ")")
    except ValueError as exc:
        parser.error(str(exc))
    finally:
        store.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
