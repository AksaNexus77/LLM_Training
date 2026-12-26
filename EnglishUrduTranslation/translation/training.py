"""Custom training loop with masking, early stopping and LR scheduling."""
import json
import random

import numpy as np
import pandas as pd
import tensorflow as tf

from . import config
from .data import PAD_ID, make_arrays, prepare_data
from .model import build_model


def masked_totals(targets, logits):
    """Summed loss, correct predictions and token count, ignoring padding."""
    loss = tf.keras.losses.sparse_categorical_crossentropy(targets, logits, from_logits=True)
    mask = tf.cast(tf.not_equal(targets, PAD_ID), tf.float32)
    correct = tf.cast(tf.equal(tf.argmax(logits, -1, output_type=tf.int32), targets), tf.float32)
    return tf.reduce_sum(loss * mask), tf.reduce_sum(correct * mask), tf.reduce_sum(mask)


def make_steps(model, optimizer=None):
    signature = [tf.TensorSpec((None, None), tf.int32)] * 3

    @tf.function(input_signature=signature)
    def train_step(source, dec_in, target):
        with tf.GradientTape() as tape:
            loss, correct, count = masked_totals(target, model((source, dec_in), training=True))
            mean_loss = loss / count
        grads = tape.gradient(mean_loss, model.trainable_variables)
        optimizer.apply_gradients(zip(grads, model.trainable_variables))
        return loss, correct, count

    @tf.function(input_signature=signature)
    def eval_step(source, dec_in, target):
        return masked_totals(target, model((source, dec_in), training=False))

    return train_step, eval_step


def run_epoch(step, arrays, batch_size, shuffle=False):
    """Run one pass. Returns (mean token loss, token accuracy)."""
    ds = tf.data.Dataset.from_tensor_slices(arrays)
    if shuffle:
        ds = ds.shuffle(len(arrays[0]))
    totals = np.zeros(3)
    for batch in ds.batch(batch_size):
        totals += [float(v) for v in step(*batch)]
    return totals[0] / totals[2], totals[1] / totals[2]


def plot_history(history, path=None):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.5))
    for ax, key in zip(axes, ("loss", "accuracy")):
        ax.plot(history["epoch"], history[key], label="train")
        ax.plot(history["epoch"], history["val_" + key], label="validation")
        ax.set_xlabel("epoch")
        ax.set_title(key)
        ax.legend()
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=120)
    return fig


def train(epochs=config.EPOCHS, batch_size=config.BATCH_SIZE, limit=None):
    random.seed(config.SEED)
    tf.keras.utils.set_random_seed(config.SEED)

    # Old weights would not match the new vocabularies, so remove them first.
    (config.CHECKPOINT_DIR / config.WEIGHTS_FILE).unlink(missing_ok=True)
    train_df, val_df, _, en_vocab, ur_vocab, stats = prepare_data(limit)
    print(json.dumps(stats, indent=2))
    train_arrays = make_arrays(train_df, en_vocab, ur_vocab)
    val_arrays = make_arrays(val_df, en_vocab, ur_vocab)

    settings = dict(en_vocab_size=len(en_vocab), ur_vocab_size=len(ur_vocab),
                    embed_dim=config.EMBED_DIM, enc_units=config.ENC_UNITS,
                    dec_units=config.DEC_UNITS, dropout=config.DROPOUT)
    model = build_model(settings)
    (config.CHECKPOINT_DIR / config.MODEL_CONFIG_FILE).write_text(json.dumps(settings, indent=2))

    optimizer = tf.keras.optimizers.Adam(config.LEARNING_RATE, clipnorm=config.CLIP_NORM)
    train_step, eval_step = make_steps(model, optimizer)

    history = {k: [] for k in ("epoch", "loss", "accuracy", "val_loss", "val_accuracy", "lr")}
    best, waited = float("inf"), 0
    for epoch in range(1, epochs + 1):
        lr = float(optimizer.learning_rate.numpy())
        loss, acc = run_epoch(train_step, train_arrays, batch_size, shuffle=True)
        val_loss, val_acc = run_epoch(eval_step, val_arrays, batch_size)
        for key, value in zip(history, (epoch, loss, acc, val_loss, val_acc, lr)):
            history[key].append(value)
        print(f"epoch {epoch:3d}  loss {loss:.3f}  acc {acc:.3f}  "
              f"val_loss {val_loss:.3f}  val_acc {val_acc:.3f}  lr {lr:.1e}", flush=True)
        pd.DataFrame(history).to_csv(config.OUTPUT_DIR / "training_history.csv", index=False)

        if val_loss < best - 1e-4:
            best, waited = val_loss, 0
            model.save_weights(config.CHECKPOINT_DIR / config.WEIGHTS_FILE)
        else:
            waited += 1
            if waited % config.LR_PATIENCE == 0:
                optimizer.learning_rate.assign(max(lr * config.LR_FACTOR, config.MIN_LR))
            if waited >= config.PATIENCE:
                print("Early stopping.")
                break

    if best == float("inf"):
        raise RuntimeError("Validation loss was never finite; no checkpoint was saved.")
    import matplotlib.pyplot as plt
    plt.close(plot_history(history, config.OUTPUT_DIR / "training_curves.png"))
    return history
