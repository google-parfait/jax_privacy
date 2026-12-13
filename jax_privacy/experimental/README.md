<!-- Copyright 2026 DeepMind Technologies Limited.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License. -->

This directory houses prototype APIs and features for the JAX Privacy library
that are under active development and evaluation. These APIs are considered
experimental, meaning their interfaces might change, and they may eventually
be integrated into the core jax_privacy library or potentially deprecated.

## Disclaimer

APIs within the experimental/ directory are subject to change without notice.
Use them at your own risk while they are being developed and tested.
Feedback on these experimental features is welcome!

## PRISM for LoRA

Use `jax_privacy.optimizers.prism` with the existing per-example clipping and
Gaussian privatization APIs. The example trains a small adapter on synthetic
data with a nonzero noise multiplier. Its fixed noise seed makes this synthetic
run reproducible. Use a fresh, secret noise seed for private training.

```bash
python -m examples.dp_sgd_prism_lora
```

- Register both factors with a callback on their PyTree paths. Return
  `(pair_id, "A")` or `(pair_id, "B")` for matrices with rank on the last
  axis. The product is `A @ B.T`. For storage as `A @ B`, register the right
  matrix with `LoRAFactor(pair_id, "B", rank_axis=0)`. The class is in
  `jax_privacy.experimental.prism`.
- Returning `None` freezes a leaf. Close over large frozen base weights in
  your loss to avoid computing their gradients or sampling unused noise.
  The loss must depend on each registered pair through its product.
- Use one scalar clipping threshold for all pairs and an independent
  Gaussian privatizer. Set `noise_stddev` to the multiplier times the
  sensitivity returned by the configured clipped gradient. It is measured
  in the units of the released gradient, including any public denominator.
  The optimizer uses this value for postprocessing. Sampling, clipping,
  Gaussian noise generation and accounting are handled by JAX Privacy.
- The adaptive update uses a minimum-norm horizontal lift in a balanced
  gauge, bias-corrected first and matrix second moments, an eigenvalue floor
  of `0.5 * noise_stddev**2`, and a condition-number limit of 10,000. This
  follows the scalar-floor training configuration in the reference
  implementation. Retraction uses a truncated SVD of a small core.
- Use well-conditioned full-rank factors for fixed-rank PRISM. At a
  rank-deficient initialization the optimizer takes a projected gradient step
  in the directions observable from those factors and resets the moments.
  With one zero factor the other factor determines the initial subspace.
  With two zero factors the product remains zero. Different gauges produce
  the same intrinsic Gaussian distribution; the same seed can produce
  different draws in different bases.

The [paper](https://arxiv.org/abs/2606.00944) describes the method.
The [reference implementation](https://github.com/osu-srml/PRISM-DP-LoRA)
includes the PyTorch training configuration.
