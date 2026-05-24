
import numpy as np
import pandas as pd
from statsmodels.tsa.vector_ar.var_model import VARResults
import logging

from src.config import VAR_VARIABLES, OUTPUT_TAB

log = logging.getLogger(__name__)


def get_cholesky_matrix(var_result: VARResults) -> np.ndarray:
    """
    Compute Cholesky decomposition of residual covariance matrix.
    Adds small regularisation if matrix is near-singular.
    """
    # Get covariance matrix as plain numpy array — critical
    sigma = np.array(var_result.sigma_u)
    n     = sigma.shape[0]

    log.info(f"Residual covariance matrix (sigma_u):\n{np.round(sigma, 6)}")
    log.info(f"sigma_u contains NaN: {np.isnan(sigma).any()}")
    log.info(f"sigma_u min diagonal: {np.diag(sigma).min():.8f}")

    # Check for NaN in covariance matrix
    if np.isnan(sigma).any():
        log.error("sigma_u contains NaN — VAR residuals are corrupted.")
        log.error("Check that VAR was fitted on clean stationary data.")
        raise ValueError("Covariance matrix contains NaN.")

    # Small regularisation to ensure positive definiteness
    # Adds a tiny amount to diagonal (1e-10 * identity)
    sigma_reg = sigma + np.eye(n) * 1e-10

    try:
        P = np.linalg.cholesky(sigma_reg)
        log.info(f"Cholesky matrix P:\n{np.round(P, 6)}")
    except np.linalg.LinAlgError as e:
        log.error(f"Cholesky decomposition failed: {e}")
        log.error("Matrix eigenvalues: " + str(np.linalg.eigvalsh(sigma_reg)))
        raise

    impact_df = pd.DataFrame(
        P,
        index=VAR_VARIABLES,
        columns=[f"shock_{v}" for v in VAR_VARIABLES]
    )
    impact_df.to_csv(OUTPUT_TAB / "cholesky_impact_matrix.csv")
    return P


def get_structural_shocks(
    var_result: VARResults,
    cholesky_P: np.ndarray
) -> pd.DataFrame:
    """
    Recover structural shocks e_t = P^{-1} * u_t.
    Explicitly converts residuals to numpy to avoid
    silent NaN from pandas index misalignment.
    """
    # Force numpy array — this is the critical fix
    residuals_df = var_result.resid
    residuals    = residuals_df.values.astype(float)   # shape: (T, 4)
    resid_index  = residuals_df.index

    log.info(f"Residuals shape: {residuals.shape}")
    log.info(f"Residuals NaN count: {np.isnan(residuals).sum()}")
    log.info(f"Residuals sample (first 3 rows):\n{residuals[:3]}")

    # Verify no NaN in residuals
    if np.isnan(residuals).any():
        log.warning("Residuals contain NaN — dropping NaN rows")
        mask      = ~np.isnan(residuals).any(axis=1)
        residuals = residuals[mask]
        resid_index = resid_index[mask]

    # Invert Cholesky matrix
    P_inv  = np.linalg.inv(cholesky_P)

    # Compute structural shocks: e_t = P^{-1} u_t
    # residuals: (T, 4), P_inv.T: (4, 4)
    shocks = residuals @ P_inv.T           # shape: (T, 4)

    log.info(f"Structural shocks shape: {shocks.shape}")
    log.info(f"Structural shocks NaN count: {np.isnan(shocks).sum()}")
    log.info(f"Shocks sample (first 3 rows):\n{shocks[:3]}")
    log.info(f"Oil shock std: {shocks[:, 0].std():.4f} (should be ~1.0)")

    shock_df = pd.DataFrame(
        shocks,
        index=resid_index,
        columns=[f"shock_{v}" for v in VAR_VARIABLES]
    )

    # Verify shocks look right
    log.info(f"\nShock summary statistics:")
    log.info(shock_df.describe().round(4).to_string())

    # Top 10 largest oil shocks — should align with 1973, 1979, 2022
    log.info("\nTop 10 oil shock quarters:")
    log.info(shock_df["shock_oil_ret"].abs().nlargest(10).to_string())

    shock_df.to_csv(OUTPUT_TAB / "structural_shocks.csv")
    return shock_df


def validate_identification(shock_df: pd.DataFrame) -> None:
    """Check structural shocks are orthogonal (correlation ~ 0)."""
    # Drop any NaN before computing correlation
    clean = shock_df.dropna()
    if len(clean) == 0:
        log.error("No valid shock observations — cannot validate identification.")
        return

    corr = clean.corr()
    log.info("\nShock correlation matrix (should be near identity):")
    log.info(corr.round(4).to_string())

    for i, c1 in enumerate(shock_df.columns):
        for j, c2 in enumerate(shock_df.columns):
            if i < j:
                val = corr.loc[c1, c2]
                if abs(val) > 0.05:
                    log.warning(
                        f"High correlation {c1} vs {c2}: {val:.4f}"
                    )