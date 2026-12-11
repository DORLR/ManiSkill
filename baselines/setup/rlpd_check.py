import jax, flax, optax, gym, tensorflow_probability
import rlpd.distributions  # noqa: F401  (needs tensorflow_probability.substrates.jax, see rlpd_sitecustomize.py)
assert hasattr(tensorflow_probability.substrates.jax, 'distributions')
print("rlpd ok", jax.__version__, flax.__version__, optax.__version__, gym.__version__)
