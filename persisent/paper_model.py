"""Figure-aligned, explicitly reconstructed Keras BiGRU-CNN.

Custom mask layers are registered for safe .keras serialization. CPU and GPU
use the same model; tokens 0 are padding, not unknown.
"""
from __future__ import annotations
from dataclasses import asdict, dataclass
import json
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

@dataclass(frozen=True)
class Config:
    max_len: int = 60
    gru_units: int = 32
    conv_filters: int = 64
    kernel_size: int = 4
    pool_size: int = 2
    dense_units: int = 128
    noise_std: float = 0.3
    dropout: float = 0.2
    learning_rate: float = .001
    batch_size: int = 128
    epochs: int = 50
    patience: int = 5
    seed: int = 2000
    threshold: float = .5
    freeze_embedding: bool = True
    balanced_class_weights: bool = False

    def __post_init__(self):
        if min(self.max_len,self.gru_units,self.conv_filters,self.kernel_size,self.pool_size,self.dense_units,self.batch_size,self.epochs) < 1:
            raise ValueError("Positive dimensions and training lengths required")
        if self.patience < 0 or not (0 <= self.dropout < 1 and self.noise_std >= 0 and self.learning_rate > 0 and 0 < self.threshold < 1):
            raise ValueError("Invalid optimizer, regularization or threshold")
        if self.epochs > 50:
            raise ValueError("Paper-aligned maximum is 50 epochs")

    @classmethod
    def read(cls, path=None):
        if path is None:
            return cls()
        with open(path,encoding="utf-8") as file:
            return cls(**json.load(file))

    def to_dict(self):
        return asdict(self)

@keras.utils.register_keras_serializable(package="PersiSentNet")
class TokenMask(layers.Layer):
    def call(self, tokens):
        return tf.not_equal(tokens, 0)

@keras.utils.register_keras_serializable(package="PersiSentNet")
class ZeroPadding(layers.Layer):
    def call(self, inputs):
        values, valid = inputs
        return tf.where(valid[...,None], values, tf.zeros_like(values))

@keras.utils.register_keras_serializable(package="PersiSentNet")
class MaskedLocalMax(layers.Layer):
    def __init__(self, size=2, **kwargs):
        super().__init__(**kwargs)
        self.size = int(size)
    def call(self, inputs):
        x, valid = inputs
        # Mask away padded positions, including negative valid activations.
        neg_inf = tf.cast(float("-inf"), x.dtype)
        x = tf.where(valid[...,None], x, neg_inf)
        pooled = tf.nn.max_pool1d(x, self.size, self.size, "SAME")
        pooled_valid = tf.nn.max_pool1d(tf.cast(valid[...,None],tf.float32),self.size,self.size,"SAME") > 0
        return tf.where(pooled_valid,pooled,tf.zeros_like(pooled)), tf.squeeze(pooled_valid,-1)
    def get_config(self):
        return {**super().get_config(),"size":self.size}

@keras.utils.register_keras_serializable(package="PersiSentNet")
class MaskedGlobalMax(layers.Layer):
    def call(self, inputs):
        x, valid = inputs
        masked = tf.where(valid[...,None],x,tf.cast(float("-inf"),x.dtype))
        pooled = tf.reduce_max(masked,axis=1)
        return tf.where(tf.reduce_any(valid,axis=1,keepdims=True),pooled,tf.zeros_like(pooled))

def build_paper_model(weights: np.ndarray, config=Config(), *, second_gru_units=0):
    """Weights include explicit zero row followed by the SentencePiece rows."""
    if weights.ndim != 2 or weights.shape[0] < 2 or not np.isfinite(weights).all() or np.any(weights[0]):
        raise ValueError("Expected finite embedding table with zero pad row")
    inputs = keras.Input(shape=(None,),dtype="int32",name="token_ids")
    valid = TokenMask(name="token_mask")(inputs)
    x = layers.Embedding(weights.shape[0],weights.shape[1],
        embeddings_initializer="zeros",
        trainable=not config.freeze_embedding,name="bpemb")(inputs)
    x = layers.GaussianNoise(config.noise_std,name="embedding_noise")(x)
    x = layers.Dropout(config.dropout,name="embedding_dropout")(x)
    x = ZeroPadding(name="mask_embedding")([x,valid])
    x = layers.Bidirectional(layers.GRU(config.gru_units,return_sequences=True),
                            name="bigru")(x,mask=valid)
    x = ZeroPadding(name="mask_gru")([x,valid])
    if second_gru_units:
        x = layers.Bidirectional(layers.GRU(second_gru_units,return_sequences=True),
                                name="bigru2")(x,mask=valid)
        x = ZeroPadding(name="mask_gru2")([x,valid])
    for i in (1,2):
        x = layers.Conv1D(config.conv_filters,config.kernel_size,padding="same",name=f"conv{i}")(x)
        # Keras BN accepts a boolean (batch,time) mask, excluding padded
        # activations from training statistics. Mask output again after ReLU.
        x = layers.BatchNormalization(name=f"bn{i}")(x,mask=valid)
        x = layers.Activation("relu",name=f"relu{i}")(x)
        x = ZeroPadding(name=f"mask_conv{i}")([x,valid])
        if i==1:
            x,valid = MaskedLocalMax(config.pool_size,name="local_max")([x,valid])
    x = MaskedGlobalMax(name="global_max")([x,valid])
    x = layers.Dense(config.dense_units,activation="relu",name="dense")(x)
    probabilities = layers.Dense(1,activation="sigmoid",name="probability")(x)
    model = keras.Model(inputs,probabilities,name="persisentnet_reconstructed")
    model.get_layer("bpemb").set_weights([weights])
    model.compile(optimizer=keras.optimizers.Adam(config.learning_rate),
                  loss=keras.losses.BinaryCrossentropy(),
                  metrics=[keras.metrics.BinaryAccuracy(name="accuracy")])
    return model
