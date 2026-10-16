"""
Training Script for TensorEdge-Vision.
Generates industrial inspection data, serializes TFRecords, executes
CustomTrainer with explicit tf.GradientTape, and saves checkpoints.
"""

import argparse
import os
import yaml
import numpy as np
import tensorflow as tf

from tensoredge.core.model import TensorEdgeAnomalyNet
from tensoredge.core.losses import MultiTaskCompositeLoss
from tensoredge.core.lr_schedules import CosineDecayWithWarmup
from tensoredge.data.synthetic import SyntheticDefectGenerator
from tensoredge.data.dataset import create_tfdata_pipeline
from tensoredge.engine.trainer import CustomTrainer
from tensoredge.engine.evaluator import AnomalyEvaluator
from tensoredge.utils.logger import get_logger

logger = get_logger("tensoredge.train")


def main():
    parser = argparse.ArgumentParser(description="Train TensorEdge-Vision Model")
    parser.add_argument("--config", type=str, default="configs/default_config.yaml", help="Path to YAML config")
    parser.add_argument("--epochs", type=int, default=None, help="Override epochs from config")
    parser.add_argument("--batch_size", type=int, default=None, help="Override batch size")
    parser.add_argument("--samples", type=int, default=None, help="Number of synthetic samples")
    args = parser.parse_args()

    # Load configuration
    with open(args.config, "r") as f:
        config = yaml.safe_load(f)

    epochs = args.epochs or config["training"]["epochs"]
    batch_size = args.batch_size or config["data"]["batch_size"]
    num_samples = args.samples or config["data"]["num_synthetic_samples"]
    img_h = config["data"]["image_height"]
    img_w = config["data"]["image_width"]

    logger.info(f"Generating {num_samples} procedural industrial inspection samples ({img_h}x{img_w})...")
    generator = SyntheticDefectGenerator(height=img_h, width=img_w, seed=42)
    images, masks, labels, defect_types = generator.generate_batch(num_samples, anomaly_ratio=0.5)

    # Train / Val split (80 / 20)
    val_split = config["data"]["val_split"]
    val_count = int(num_samples * val_split)
    train_count = num_samples - val_count

    train_imgs, val_imgs = images[:train_count], images[train_count:]
    train_masks, val_masks = masks[:train_count], masks[train_count:]
    train_labels, val_labels = labels[:train_count], labels[train_count:]

    logger.info(f"Dataset partitioned: {train_count} train samples, {val_count} validation samples.")

    # Create tf.data pipelines
    train_ds = create_tfdata_pipeline(
        train_imgs, train_masks, train_labels,
        batch_size=batch_size, is_training=True,
        augment_config=config["data"]["augmentation"],
    )
    val_ds = create_tfdata_pipeline(
        val_imgs, val_masks, val_labels,
        batch_size=batch_size, is_training=False,
    )

    # Build model
    logger.info("Instantiating TensorEdgeAnomalyNet...")
    model = TensorEdgeAnomalyNet(
        base_filters=config["model"]["base_filters"],
        latent_dim=config["model"]["latent_dim"],
        projection_dim=config["model"]["projection_dim"],
        use_spatial_attention=config["model"]["use_spatial_attention"],
        dropout_rate=config["model"]["dropout_rate"],
    )

    # Setup learning rate schedule & optimizer
    steps_per_epoch = train_count // batch_size
    total_steps = steps_per_epoch * epochs
    warmup_steps = steps_per_epoch * config["training"]["warmup_epochs"]

    lr_schedule = CosineDecayWithWarmup(
        initial_learning_rate=config["training"]["learning_rate"],
        decay_steps=total_steps,
        warmup_steps=warmup_steps,
        min_learning_rate=config["training"]["min_learning_rate"],
    )
    optimizer = tf.keras.optimizers.AdamW(
        learning_rate=lr_schedule,
        weight_decay=config["training"]["weight_decay"],
    )

    # Composite loss
    loss_weights = config["training"]["loss_weights"]
    loss_fn = MultiTaskCompositeLoss(
        w_ssim=loss_weights["reconstruction_ssim"],
        w_l1=loss_weights["reconstruction_l1"],
        w_focal=loss_weights["anomaly_focal"],
        w_latent=loss_weights["latent_contrastive"],
    )

    # Initialize trainer
    trainer = CustomTrainer(
        model=model,
        optimizer=optimizer,
        loss_fn=loss_fn,
        gradient_clip_norm=config["training"]["gradient_clip_norm"],
        jit_compile=config["training"]["xla_compile"],
    )

    # Train
    checkpoint_dir = "models/checkpoints"
    logger.info(f"Starting training for {epochs} epochs...")
    history = trainer.fit(
        train_ds=train_ds,
        val_ds=val_ds,
        epochs=epochs,
        checkpoint_dir=checkpoint_dir,
        early_stopping_patience=config["training"]["early_stopping_patience"],
    )

    # Final Evaluation
    logger.info("Executing comprehensive diagnostic evaluation on validation set...")
    evaluator = AnomalyEvaluator(model)
    eval_results = evaluator.evaluate(val_imgs, val_labels, test_masks=val_masks)

    logger.info(f"Validation AUROC: {eval_results['auroc']:.4f}")
    logger.info(f"Validation PR-AUC: {eval_results['pr_auc']:.4f}")
    logger.info(f"Validation Best F1: {eval_results['best_f1']:.4f} (at threshold {eval_results['optimal_threshold']:.4f})")
    logger.info(f"Reconstruction Mean SSIM: {eval_results['reconstruction_mean_ssim']:.4f}")
    logger.info(f"Pixel Defect Mean IoU: {eval_results['pixel_defect_mean_iou']:.4f}")

    # Save model weights
    save_path = "models/checkpoints/final_model_weights.weights.h5"
    model.save_weights(save_path)
    logger.info(f"Saved model weights to {save_path}")


if __name__ == "__main__":
    main()
