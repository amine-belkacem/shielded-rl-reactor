"""Shared helper: every numeric check reports what it got and what it expected."""

from __future__ import annotations


def assert_close(name: str, got: float, expected: float, rel: float = 0.0, abs_: float = 0.0) -> None:
    """Fail with an ECHEC message that shows both values.

    Passes when |got - expected| <= max(abs_, rel * |expected|).
    """
    tol = max(abs_, rel * abs(expected))
    if not abs(got - expected) <= tol:
        raise AssertionError(
            f"ECHEC {name}: obtenu {got:.9g}, attendu {expected:.9g} "
            f"(ecart {abs(got - expected):.3g}, tolerance {tol:.3g})"
        )
