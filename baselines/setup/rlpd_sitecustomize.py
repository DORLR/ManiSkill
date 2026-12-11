# Installed as sitecustomize.py in the RLPD env (container and Alliance). RLPD accesses
# tensorflow_probability.substrates.jax as an attribute; without TensorFlow that submodule is only loaded by an
# explicit import. Env-level fix, RLPD code unchanged.
import tensorflow_probability.substrates.jax  # noqa: F401,E402
