import jax
import jax.numpy as jnp

def masked_mean(x: jax.Array, mask: jax.Array, axis: int) -> jax.Array:
    """
    Returns a float32 array with the shape of x without the given axis, holding the mean of the valid entries. """
    # Keep the same shape as x, replacing masked-out entries by 0.
    # jnp.where is safe even if masked-out x entries are NaN/Inf.
    selected = jnp.where(mask, x, jnp.zeros_like(x))

    total = jnp.sum(selected, axis=axis)
    count = jnp.sum(mask.astype(jnp.float32), axis=axis)

    # Avoid division by zero for empty slices.
    safe_count = jnp.where(count > 0.0, count, jnp.ones_like(count))
    result = jnp.where(count > 0.0, total / safe_count, jnp.zeros_like(total))

    return result.astype(jnp.float32)
    
