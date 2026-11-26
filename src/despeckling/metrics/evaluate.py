"""One call that scores a despeckled image with every applicable metric."""
from __future__ import annotations

import numpy as np

from despeckling.metrics import full_reference as fr
from despeckling.metrics import information as info
from despeckling.metrics import no_reference as nr
from despeckling.transforms import rgb2gray

Region = tuple[slice, slice]


def evaluate(
    noisy: np.ndarray,
    filtered: np.ndarray,
    looks: float = 1,
    homogeneous: Region | None = None,
    edge_region: Region | None = None,
    reference: np.ndarray | None = None,
    optical: np.ndarray | None = None,
    bins: int = 64,
    m_index: bool = True,
) -> dict[str, float]:
    """Score `filtered` against `noisy` (both **linear intensity**, same shape).

    Parameters
    ----------
    looks:        number of looks of `noisy`.
    homogeneous:  region with constant reflectivity (ENL, mean preservation, ratio stats).
    edge_region:  region with strong edges (EPI); whole image if None.
    reference:    clean intensity, enables PSNR / SSIM / DG / EPI against the truth.
    optical:      co-registered optical image (H, W[, C]); enables leakage measures.
    """
    noisy = np.asarray(noisy, dtype=np.float64)
    filtered = np.asarray(filtered, dtype=np.float64)
    if noisy.shape != filtered.shape:
        raise ValueError(f"Shapes differ: {noisy.shape} vs {filtered.shape}.")

    # Floor for the log-domain metrics: a few zero-valued output pixels (e.g. border
    # artefacts) would otherwise dominate log-PSNR / SSIM (ln 1e-12 = -28). The number of
    # floored pixels is reported as "n_floored".
    floor = 1e-3 * float(np.median(noisy[noisy > 0]))
    out: dict[str, float] = {"n_floored": float(np.sum(filtered < floor))}
    filtered_safe = np.maximum(filtered, floor)
    ratio = nr.ratio_image(noisy, filtered_safe)
    log_filtered = np.log(filtered_safe)

    if homogeneous is not None:
        out["enl"] = nr.enl(filtered, homogeneous)
        out["enl_noisy"] = nr.enl(noisy, homogeneous)
        out["mean_preservation"] = nr.mean_preservation(noisy, filtered, homogeneous)
        out["ssi"] = nr.ssi(noisy, filtered, homogeneous)
        stats = nr.ratio_statistics(noisy, filtered, homogeneous)
        out.update({f"ratio_{k}": v for k, v in stats.items()})

    if m_index:
        out.update({f"m_index_{k}" if k != "M" else "m_index": v for k, v in nr.m_index(noisy, filtered, looks).items()})

    out["esi_h"] = nr.esi(noisy, filtered, "horizontal")
    out["esi_v"] = nr.esi(noisy, filtered, "vertical")
    out["epi_vs_noisy"] = nr.epi(noisy, filtered, edge_region)
    out["nmi_ratio_filtered"] = info.normalized_mutual_information(np.log(ratio + 1e-12), log_filtered, bins)

    if optical is not None:
        guide = rgb2gray(optical) if np.ndim(optical) == 3 else np.asarray(optical, dtype=np.float64)
        out["nmi_ratio_optical"] = info.normalized_mutual_information(np.log(ratio + 1e-12), guide, bins)
        out["nmi_filtered_optical"] = info.normalized_mutual_information(log_filtered, guide, bins)
        out["nmi_noisy_optical"] = info.normalized_mutual_information(np.log(np.maximum(noisy, floor)), guide, bins)

    if reference is not None:
        reference = np.asarray(reference, dtype=np.float64)
        log_ref = np.log(np.maximum(reference, floor))
        out["psnr_log"] = fr.psnr(log_ref, log_filtered)
        out["ssim_log"] = fr.ssim(log_ref, log_filtered, data_range=float(log_ref.max() - log_ref.min()))
        out["despeckling_gain"] = fr.despeckling_gain(reference, noisy, filtered)
        out["epi_vs_reference"] = nr.epi(reference, filtered, edge_region)

    return out
