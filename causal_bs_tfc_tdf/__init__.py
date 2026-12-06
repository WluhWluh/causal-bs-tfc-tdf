"""Causal Band-Split 2-Stem TFC-TDF vocal separator (44.1 kHz, 34.83 ms latency)."""

from .frontend import (
    CausalAgcIirGated,
    WolaGainDelayLine,
    align_env_numpy,
    causal_agc_gains,
    compute_transient_env,
    hann_periodic_numpy,
    pack_complex,
    resolve_tflite_io,
    spectrogram,
    spectrogram_packed_numpy,
    sqrt_hann_numpy,
    sqrt_hann_window,
    synthesise_numpy,
    to_audio,
    transient_env_numpy,
)
from .model import (
    CausalBsTfcTdf,
    ModelConfig,
    infer_vocal_spec,
    load_checkpoint_model,
    strip_batch_norm,
)

__all__ = [
    "CausalAgcIirGated",
    "CausalBsTfcTdf",
    "ModelConfig",
    "WolaGainDelayLine",
    "align_env_numpy",
    "causal_agc_gains",
    "compute_transient_env",
    "hann_periodic_numpy",
    "infer_vocal_spec",
    "load_checkpoint_model",
    "pack_complex",
    "resolve_tflite_io",
    "spectrogram",
    "spectrogram_packed_numpy",
    "sqrt_hann_numpy",
    "sqrt_hann_window",
    "strip_batch_norm",
    "synthesise_numpy",
    "to_audio",
    "transient_env_numpy",
]
