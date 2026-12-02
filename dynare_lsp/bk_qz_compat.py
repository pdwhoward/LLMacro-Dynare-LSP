"""Dynare-compatible QZ zero-threshold evidence for the BK checker.

Dynare treats a generalized Schur pair with both |alpha| and |beta| below
``qz_zero_threshold`` (default 1e-6) as a singular 0/0 root.  SciPy's QZ
routine can return tiny nonzero values for the same structure, so exact-zero
tests can miss a genuinely singular pencil.  This compatibility layer keeps
the existing BK implementation as the source of timing/Jacobian/rank logic and
adds Dynare's numerical classification consistently to CLI, LSP, and MCP users.
"""

from __future__ import annotations

from dataclasses import replace
from typing import List, Optional, Tuple

DEFAULT_QZ_ZERO_THRESHOLD = 1e-6
DEFAULT_BOUNDARY_TOL = 1e-5


def _qz_evidence(
    result,
    *,
    unit_root_tol: float,
    qz_zero_threshold: float,
    boundary_tol: float,
) -> Optional[Tuple[bool, float, List[complex]]]:
    """Return (singular_0_over_0, qz_criterium, near-boundary roots).

    Reads the ordered QZ pairs the BK check already computed (for a model
    with leads/lags beyond one period, those of its auxiliary-variable
    form), so the Jacobian and QZ decomposition run once per check.
    ``None`` when the check stopped before the decomposition.
    """
    pairs = getattr(result, "qz_pairs", None)
    if pairs is None:
        return None
    try:
        import numpy as np

        alpha, beta = pairs
        qz_criterium = 1.0 + unit_root_tol

        # mjdgges: any(abs(alpha_r) <= zhreshold & abs(beta) <= zhreshold)
        singular = any(
            abs(complex(av).real) <= qz_zero_threshold
            and abs(complex(bv)) <= qz_zero_threshold
            for av, bv in zip(alpha, beta)
        )
        near: List[complex] = []
        for av, bv in zip(alpha, beta):
            av = complex(av)
            bv = complex(bv)
            if abs(av) < qz_zero_threshold and abs(bv) < qz_zero_threshold:
                continue
            if abs(bv) < qz_zero_threshold:
                continue
            root = av / bv
            if np.isfinite(abs(root)) and abs(abs(root) - qz_criterium) <= boundary_tol:
                near.append(root)
        return singular, qz_criterium, near
    except Exception:
        return None


def install() -> None:
    """Patch the public BK API once, preserving all existing solver logic."""
    from . import bk_check as bk

    if getattr(bk, "_dynare_qz_compat_installed", False):
        return

    original_check = bk.check_blanchard_kahn
    original_to_diagnostics = bk.bk_to_diagnostics

    def check_blanchard_kahn(
        model,
        ss_values,
        unit_root_tol: Optional[float] = None,
        *,
        qz_zero_threshold: float = DEFAULT_QZ_ZERO_THRESHOLD,
        boundary_tol: float = DEFAULT_BOUNDARY_TOL,
        _allow_auxiliary_transform: bool = True,
    ):
        if unit_root_tol is None:
            user_criterium = bk.user_qz_criterium(model)
            unit_root_tol = (
                user_criterium if user_criterium is not None
                else bk.DYNARE_DEFAULT_QZ_CRITERIUM
            ) - 1.0
        result = original_check(
            model,
            ss_values,
            unit_root_tol,
            _allow_auxiliary_transform=_allow_auxiliary_transform,
        )
        evidence = _qz_evidence(
            result,
            unit_root_tol=unit_root_tol,
            qz_zero_threshold=qz_zero_threshold,
            boundary_tol=boundary_tol,
        )
        setattr(result, "qz_zero_threshold", qz_zero_threshold)
        setattr(result, "qz_criterium", 1.0 + unit_root_tol)
        setattr(result, "singular_qz", False)
        setattr(result, "near_boundary_eigenvalues", [])
        if evidence is None:
            return result
        singular, qz_criterium, near = evidence
        setattr(result, "qz_criterium", qz_criterium)
        setattr(result, "near_boundary_eigenvalues", near)
        legacy_exact_singularity = (
            not result.satisfied
            and not result.eigenvalues
            and "0/0" in (result.message or "")
        )
        if singular and not legacy_exact_singularity:
            singular_result = replace(
                result,
                satisfied=False,
                eigenvalues=[],
                message=(
                    "Blanchard-Kahn conditions cannot be uniquely classified: "
                    "the generalized Schur decomposition contains a singular "
                    "0/0 eigenvalue whose numerator and denominator are both "
                    f"below Dynare's qz_zero_threshold={qz_zero_threshold:g}. "
                    "The linearized model does not admit a unique local solution."
                ),
            )
            setattr(singular_result, "qz_zero_threshold", qz_zero_threshold)
            setattr(singular_result, "qz_criterium", qz_criterium)
            setattr(singular_result, "singular_qz", True)
            setattr(singular_result, "near_boundary_eigenvalues", near)
            return singular_result
        return result

    def bk_to_diagnostics(result, model):
        if getattr(result, "singular_qz", False):
            rng = model.model_block_range or bk.SourceRange(
                bk.Position(0, 0), bk.Position(0, 1)
            )
            diagnostics = [
                bk.Diagnostic(
                    range=rng,
                    severity=bk.Severity.WARNING,
                    message=result.message,
                    source="dynare",
                    code="W072",
                )
            ]
        else:
            diagnostics = original_to_diagnostics(result, model)

        near = list(getattr(result, "near_boundary_eigenvalues", []) or [])
        if near:
            rng = model.model_block_range or bk.SourceRange(
                bk.Position(0, 0), bk.Position(0, 1)
            )
            criterion = float(getattr(result, "qz_criterium", 1.000001))
            preview = ", ".join(f"{abs(value):.8g}" for value in near[:4])
            diagnostics.append(
                bk.Diagnostic(
                    range=rng,
                    severity=bk.Severity.INFORMATION,
                    message=(
                        "Blanchard-Kahn classification is numerically sensitive: "
                        f"eigenvalue modulus {preview} lies very near the QZ "
                        f"stability cutoff {criterion:.8g}."
                    ),
                    source="dynare",
                    code="I072",
                )
            )
        return diagnostics

    bk.check_blanchard_kahn = check_blanchard_kahn
    bk.bk_to_diagnostics = bk_to_diagnostics
    setattr(bk, "_dynare_qz_compat_installed", True)
