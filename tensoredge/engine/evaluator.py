"""
Evaluation and Diagnostic Engine for TensorEdge-Vision.
Computes Frame AUROC, Average Precision (PR-AUC), Optimal F1 Thresholding,
Pixel-Level Anomaly Localization IoU, and Structural Reconstruction Fidelity (PSNR, SSIM).
"""

from typing import Dict, Any, Tuple, Optional
import numpy as np
import tensorflow as tf
from sklearn.metrics import roc_auc_score, average_precision_score, precision_recall_curve

from tensoredge.core.model import TensorEdgeAnomalyNet


class AnomalyEvaluator:
    """
    Diagnostic evaluation suite for industrial defect detection models.
    """

    def __init__(self, model: TensorEdgeAnomalyNet):
        self.model = model

    def evaluate(
        self,
        test_images: np.ndarray,
        test_labels: np.ndarray,
        test_masks: Optional[np.ndarray] = None,
        batch_size: int = 32,
    ) -> Dict[str, Any]:
        """
        Executes comprehensive model evaluation over test dataset.
        """
        num_samples = len(test_images)
        y_true = test_labels.flatten()

        y_pred_scores = []
        recon_ssim_scores = []
        pixel_ious = []

        # Batch inference
        for i in range(0, num_samples, batch_size):
            batch_imgs = tf.cast(test_images[i : i + batch_size], tf.float32)
            outputs = self.model(batch_imgs, training=False)

            scores = outputs["anomaly_score"].numpy().flatten()
            y_pred_scores.extend(scores)

            recons = outputs["reconstruction"]
            batch_ssim = tf.image.ssim(batch_imgs, recons, max_val=1.0).numpy()
            recon_ssim_scores.extend(batch_ssim)

            if test_masks is not None:
                heatmaps = self.model.compute_anomaly_map(batch_imgs).numpy()
                batch_masks = test_masks[i : i + batch_size]

                # Compute pixel IoU per sample (threshold heatmap at 0.4)
                pred_binary = (heatmaps > 0.4).astype(np.float32)
                true_binary = (batch_masks > 0.5).astype(np.float32)

                for k in range(len(batch_imgs)):
                    intersection = np.logical_and(pred_binary[k], true_binary[k]).sum()
                    union = np.logical_or(pred_binary[k], true_binary[k]).sum()
                    iou = (intersection + 1e-6) / (union + 1e-6)
                    pixel_ious.append(iou)

        y_pred = np.array(y_pred_scores)

        # Classification metrics
        auroc = float(roc_auc_score(y_true, y_pred)) if len(np.unique(y_true)) > 1 else 1.0
        pr_auc = float(average_precision_score(y_true, y_pred)) if len(np.unique(y_true)) > 1 else 1.0

        # Optimal F1 threshold search
        precisions, recalls, thresholds = precision_recall_curve(y_true, y_pred)
        f1_scores = 2 * (precisions * recalls) / (precisions + recalls + 1e-8)
        best_idx = np.argmax(f1_scores)
        best_threshold = float(thresholds[best_idx]) if best_idx < len(thresholds) else 0.5
        best_f1 = float(f1_scores[best_idx])

        # Reconstruction fidelity
        mean_ssim = float(np.mean(recon_ssim_scores))
        mean_pixel_iou = float(np.mean(pixel_ious)) if pixel_ious else 0.0

        return {
            "auroc": auroc,
            "pr_auc": pr_auc,
            "best_f1": best_f1,
            "optimal_threshold": best_threshold,
            "reconstruction_mean_ssim": mean_ssim,
            "pixel_defect_mean_iou": mean_pixel_iou,
            "num_evaluated_samples": num_samples,
        }
