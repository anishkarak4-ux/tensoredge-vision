"""
High-Performance Custom Training Engine with tf.GradientTape.
Features XLA Graph Compilation, Gradient Clipping, Multi-Task Metric Tracking,
and Deterministic State Checkpointing.
"""

from typing import Dict, Any, Optional, List
import time
import os
import tensorflow as tf

from tensoredge.core.model import TensorEdgeAnomalyNet
from tensoredge.core.losses import MultiTaskCompositeLoss


class CustomTrainer:
    """
    Subclassed low-level training orchestrator managing explicit tf.GradientTape passes,
    XLA compilation, loss scaling, and evaluation metrics.
    """

    def __init__(
        self,
        model: TensorEdgeAnomalyNet,
        optimizer: tf.keras.optimizers.Optimizer,
        loss_fn: MultiTaskCompositeLoss,
        gradient_clip_norm: float = 1.0,
        jit_compile: bool = False,
    ):
        self.model = model
        self.optimizer = optimizer
        self.loss_fn = loss_fn
        self.gradient_clip_norm = gradient_clip_norm
        self.jit_compile = jit_compile

        # Metrics accumulators
        self.train_loss_metric = tf.keras.metrics.Mean(name="train_total_loss")
        self.train_ssim_metric = tf.keras.metrics.Mean(name="train_ssim_loss")
        self.train_l1_metric = tf.keras.metrics.Mean(name="train_l1_loss")
        self.train_focal_metric = tf.keras.metrics.Mean(name="train_focal_loss")
        self.train_auc_metric = tf.keras.metrics.AUC(name="train_auc")

        self.val_loss_metric = tf.keras.metrics.Mean(name="val_total_loss")
        self.val_ssim_metric = tf.keras.metrics.Mean(name="val_ssim_loss")
        self.val_l1_metric = tf.keras.metrics.Mean(name="val_l1_loss")
        self.val_focal_metric = tf.keras.metrics.Mean(name="val_focal_loss")
        self.val_auc_metric = tf.keras.metrics.AUC(name="val_auc")

        # Compile graph functions
        self.train_step = tf.function(self._train_step_impl, jit_compile=self.jit_compile)
        self.val_step = tf.function(self._val_step_impl, jit_compile=self.jit_compile)

    def _train_step_impl(
        self, inputs: Dict[str, tf.Tensor], targets: Dict[str, tf.Tensor]
    ) -> Dict[str, tf.Tensor]:
        """Low-level gradient step recorded under tf.GradientTape."""
        with tf.GradientTape() as tape:
            predictions = self.model(inputs["image"], training=True)
            losses = self.loss_fn.compute_loss_dict(targets, predictions)
            total_loss = losses["total_loss"]

        trainable_vars = self.model.trainable_variables
        gradients = tape.gradient(total_loss, trainable_vars)

        if self.gradient_clip_norm > 0.0:
            gradients, _ = tf.clip_by_global_norm(gradients, self.gradient_clip_norm)

        self.optimizer.apply_gradients(zip(gradients, trainable_vars))

        # Update metrics
        self.train_loss_metric.update_state(total_loss)
        self.train_ssim_metric.update_state(losses["loss_ssim"])
        self.train_l1_metric.update_state(losses["loss_l1"])
        self.train_focal_metric.update_state(losses["loss_focal"])
        self.train_auc_metric.update_state(targets["label"], predictions["anomaly_score"])

        return losses

    def _val_step_impl(
        self, inputs: Dict[str, tf.Tensor], targets: Dict[str, tf.Tensor]
    ) -> Dict[str, tf.Tensor]:
        """Inference step for validation evaluation."""
        predictions = self.model(inputs["image"], training=False)
        losses = self.loss_fn.compute_loss_dict(targets, predictions)

        self.val_loss_metric.update_state(losses["total_loss"])
        self.val_ssim_metric.update_state(losses["loss_ssim"])
        self.val_l1_metric.update_state(losses["loss_l1"])
        self.val_focal_metric.update_state(losses["loss_focal"])
        self.val_auc_metric.update_state(targets["label"], predictions["anomaly_score"])

        return losses

    def reset_metrics(self):
        """Resets all metrics state between epochs."""
        self.train_loss_metric.reset_state()
        self.train_ssim_metric.reset_state()
        self.train_l1_metric.reset_state()
        self.train_focal_metric.reset_state()
        self.train_auc_metric.reset_state()

        self.val_loss_metric.reset_state()
        self.val_ssim_metric.reset_state()
        self.val_l1_metric.reset_state()
        self.val_focal_metric.reset_state()
        self.val_auc_metric.reset_state()

    def fit(
        self,
        train_ds: tf.data.Dataset,
        val_ds: tf.data.Dataset,
        epochs: int = 20,
        checkpoint_dir: Optional[str] = None,
        early_stopping_patience: int = 5,
        verbose: bool = True,
    ) -> Dict[str, List[float]]:
        """
        Executes complete training across epochs with early stopping.
        """
        history = {
            "train_loss": [],
            "train_ssim": [],
            "train_l1": [],
            "train_auc": [],
            "val_loss": [],
            "val_ssim": [],
            "val_l1": [],
            "val_auc": [],
            "epoch_times": [],
        }

        best_val_loss = float("inf")
        patience_counter = 0

        if checkpoint_dir:
            os.makedirs(checkpoint_dir, exist_ok=True)
            checkpoint = tf.train.Checkpoint(
                model=self.model, optimizer=self.optimizer
            )
            checkpoint_manager = tf.train.CheckpointManager(
                checkpoint, directory=checkpoint_dir, max_to_keep=3
            )

        for epoch in range(1, epochs + 1):
            start_time = time.time()
            self.reset_metrics()

            # Training loop
            for batch_inputs, batch_targets in train_ds:
                self.train_step(batch_inputs, batch_targets)

            # Validation loop
            for val_inputs, val_targets in val_ds:
                self.val_step(val_inputs, val_targets)

            elapsed = time.time() - start_time

            # Log epoch results
            t_loss = float(self.train_loss_metric.result().numpy())
            t_ssim = float(self.train_ssim_metric.result().numpy())
            t_l1 = float(self.train_l1_metric.result().numpy())
            t_auc = float(self.train_auc_metric.result().numpy())

            v_loss = float(self.val_loss_metric.result().numpy())
            v_ssim = float(self.val_ssim_metric.result().numpy())
            v_l1 = float(self.val_l1_metric.result().numpy())
            v_auc = float(self.val_auc_metric.result().numpy())

            history["train_loss"].append(t_loss)
            history["train_ssim"].append(t_ssim)
            history["train_l1"].append(t_l1)
            history["train_auc"].append(t_auc)
            history["val_loss"].append(v_loss)
            history["val_ssim"].append(v_ssim)
            history["val_l1"].append(v_l1)
            history["val_auc"].append(v_auc)
            history["epoch_times"].append(elapsed)

            if verbose:
                print(
                    f"Epoch {epoch:02d}/{epochs:02d} [{elapsed:.2f}s] - "
                    f"Loss: {t_loss:.4f} (SSIM: {t_ssim:.4f}, L1: {t_l1:.4f}, AUC: {t_auc:.4f}) | "
                    f"Val Loss: {v_loss:.4f} (Val AUC: {v_auc:.4f})"
                )

            # Checkpoint & Early stopping
            if v_loss < best_val_loss:
                best_val_loss = v_loss
                patience_counter = 0
                if checkpoint_dir:
                    checkpoint_manager.save()
                    if verbose:
                        print(f"  --> Saved new best checkpoint at epoch {epoch}")
            else:
                patience_counter += 1
                if patience_counter >= early_stopping_patience:
                    if verbose:
                        print(f"Early stopping triggered at epoch {epoch} (no improvement for {early_stopping_patience} epochs).")
                    break

        return history
