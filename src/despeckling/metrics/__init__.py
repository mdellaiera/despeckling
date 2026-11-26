"""Evaluation metrics for SAR despeckling.

* `no_reference`   : ENL, CV, mean preservation, SSI, SMPI, ratio image, M-index, ESI, EPI,
                     target-to-clutter ratio.
* `full_reference` : MSE, PSNR, SSIM, despeckling gain, Pratt's FOM.
* `information`    : entropy, mutual information, normalised MI, local NMI maps.
* `evaluate`       : all applicable metrics in one call.

All functions take numpy arrays; SAR images should be **linear intensity** unless a
docstring says otherwise.
"""
from despeckling.metrics.evaluate import evaluate
from despeckling.metrics.full_reference import (
    despeckling_gain,
    edge_map,
    mse,
    pratt_fom,
    psnr,
    ssim,
)
from despeckling.metrics.information import (
    entropy,
    joint_entropy,
    local_nmi_map,
    mutual_information,
    normalized_mutual_information,
)
from despeckling.metrics.no_reference import (
    coefficient_of_variation,
    enl,
    epi,
    esi,
    find_homogeneous_blocks,
    glcm_homogeneity,
    local_enl_map,
    m_index,
    mean_preservation,
    ratio_image,
    ratio_statistics,
    smpi,
    ssi,
    target_to_clutter,
)

__all__ = [
    "evaluate",
    "coefficient_of_variation", "enl", "epi", "esi", "find_homogeneous_blocks", "glcm_homogeneity",
    "local_enl_map", "m_index", "mean_preservation", "ratio_image", "ratio_statistics", "smpi", "ssi",
    "target_to_clutter",
    "despeckling_gain", "edge_map", "mse", "pratt_fom", "psnr", "ssim",
    "entropy", "joint_entropy", "local_nmi_map", "mutual_information", "normalized_mutual_information",
]
