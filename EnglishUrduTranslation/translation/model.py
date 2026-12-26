"""Seq2Seq encoder-decoder with Luong ('general') attention.

Shapes: B = batch, S = source length, T = target length, H = DEC_UNITS.
"""
import tensorflow as tf
from tensorflow.keras import layers

from .data import PAD_ID


class Encoder(layers.Layer):
    def __init__(self, vocab_size, embed_dim, units, dropout):
        super().__init__()
        self.embedding = layers.Embedding(vocab_size, embed_dim)
        self.dropout = layers.Dropout(dropout)
        self.bilstm = layers.Bidirectional(
            layers.LSTM(units, return_sequences=True, return_state=True))

    def call(self, source, training=False):
        mask = tf.not_equal(source, PAD_ID)                      # (B, S), True = real word
        x = self.dropout(self.embedding(source), training=training)   # (B, S, E)
        # The mask stops the LSTM from reading padding.
        outputs, fh, fc, bh, bc = self.bilstm(x, mask=mask, training=training)
        h = tf.concat([fh, bh], axis=-1)                         # (B, 2*units) = (B, H)
        c = tf.concat([fc, bc], axis=-1)
        return outputs, h, c, mask                               # outputs: (B, S, H)


class LuongAttention(layers.Layer):
    def __init__(self, units):
        super().__init__()
        self.W = layers.Dense(units, use_bias=False)

    def call(self, decoder_outputs, encoder_outputs, mask):
        keys = self.W(encoder_outputs)                                  # (B, S, H)
        scores = tf.matmul(decoder_outputs, keys, transpose_b=True)     # (B, T, S)
        # A very negative score becomes (almost) zero weight after softmax.
        scores = tf.where(mask[:, tf.newaxis, :], scores, -1e9)
        weights = tf.nn.softmax(scores, axis=-1)                        # (B, T, S)
        context = tf.matmul(weights, encoder_outputs)                   # (B, T, H)
        return context, weights


class Decoder(layers.Layer):
    def __init__(self, vocab_size, embed_dim, units, dropout):
        super().__init__()
        self.embedding = layers.Embedding(vocab_size, embed_dim)
        self.dropout = layers.Dropout(dropout)
        self.lstm = layers.LSTM(units, return_sequences=True, return_state=True)
        self.attention = LuongAttention(units)
        self.combine = layers.Dense(units, activation="tanh")
        self.out = layers.Dense(vocab_size)          # logits, no softmax here

    def call(self, tokens, h, c, encoder_outputs, mask, training=False):
        x = self.dropout(self.embedding(tokens), training=training)     # (B, T, E)
        y, h, c = self.lstm(x, initial_state=[h, c], training=training)  # y: (B, T, H)
        context, weights = self.attention(y, encoder_outputs, mask)
        combined = self.combine(tf.concat([context, y], axis=-1))       # (B, T, H)
        logits = self.out(self.dropout(combined, training=training))    # (B, T, vocab)
        return logits, h, c, weights


class Seq2Seq(tf.keras.Model):
    def __init__(self, en_vocab_size, ur_vocab_size, embed_dim, enc_units, dec_units, dropout):
        super().__init__()
        if dec_units != 2 * enc_units:
            raise ValueError("DEC_UNITS must be 2 * ENC_UNITS (bidirectional encoder).")
        self.encoder = Encoder(en_vocab_size, embed_dim, enc_units, dropout)
        self.decoder = Decoder(ur_vocab_size, embed_dim, dec_units, dropout)

    def call(self, inputs, training=False):
        """Teacher forcing: the decoder reads the true previous Urdu words."""
        source, decoder_input = inputs
        enc_out, h, c, mask = self.encoder(source, training=training)
        logits, _, _, _ = self.decoder(decoder_input, h, c, enc_out, mask, training=training)
        return logits


def build_model(settings):
    """Create the model and its weights from a dictionary of settings."""
    model = Seq2Seq(**settings)
    dummy = tf.ones((1, 2), dtype=tf.int32)
    model((dummy, dummy))
    return model
