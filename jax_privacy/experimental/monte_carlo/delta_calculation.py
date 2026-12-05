# Copyright 2026 DeepMind Technologies Limited.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Utilities for calculating deltas in Monte Carlo accounting."""

from collections.abc import Callable, Iterable, Sequence
import dataclasses
import itertools

import dp_accounting
import numpy as np
import numpy.typing as npt
import scipy

from ... import _validate

DpEventOrAccountant = (
    dp_accounting.dp_event.DpEvent | dp_accounting.pld.PLDAccountant
)


@dataclasses.dataclass(frozen=True)
class PrivacyLossSamples:
  r"""Samples from a privacy loss distribution.

  Attributes:
    privacy_loss: 1D array of privacy loss samples. That is, to estimate the
      :math:`e^\varepsilon` hockey-stick divergence between :math:`P` and
      :math:`Q`, we sample :math:`x` from :math:`P` and record
      :math:`\ln(P(x)/Q(x))`.
    counts: Optional positive integer counts of each sample, of the same shape
      as ``privacy_loss``. This can be helpful if the number of samples is very
      large, in which case one can discretize the samples and pass the counts of
      each discretization. If ``None``, each sample has count 1.
    log_weights: Optional importance weights in log space, of the same shape as
      ``privacy_loss``, for samples :math:`x` drawn from a proposal distribution
      :math:`R` instead of :math:`P`. Passing :math:`\ln(P(x)/R(x))` for each
      sample keeps the estimate unbiased. If ``counts`` is also specified,
      ``log_weights`` should be interpreted as the log of the average weight for
      the ``counts`` samples.
    support_bound: An upper bound on each (weighted) sample of the hockey-stick
      divergence, see :func:`get_overall_delta`. Plain Monte Carlo samples are
      bounded by 1. If one wishes to save memory by rounding up ``privacy_loss``
      to the nearest multiple of some discretization, it is fine to set
      ``support_bound`` based on the original, unrounded samples, since the
      probability the rounded samples incorrectly pass verification is at most
      the probability the original samples do the same, and ``support_bound`` is
      used to upper bound the latter.
  """

  privacy_loss: npt.ArrayLike
  counts: npt.ArrayLike | None = None
  log_weights: npt.ArrayLike | None = None
  support_bound: float = 1.0

  def __post_init__(self):
    _validate.ndim(1, privacy_loss=self.privacy_loss)
    _validate.same_shape(**{
        k: v
        for k in ['privacy_loss', 'counts', 'log_weights']
        if (v := getattr(self, k)) is not None
    })
    if self.counts is not None:
      _validate.positive(counts=self.counts)
      counts = np.asarray(self.counts)
      if not np.issubdtype(counts.dtype, np.integer):
        raise ValueError('counts must be an integer array.')

  @property
  def num_samples(self) -> float:
    """The total count of samples."""
    if self.counts is None:
      return np.size(self.privacy_loss)
    return np.sum(self.counts)


def merge_privacy_loss_samples(
    *samples: PrivacyLossSamples,
) -> PrivacyLossSamples:
  """Merges zero or more :class:`PrivacyLossSamples` into deduplicated samples.

  Duplicate ``privacy_loss`` values across (and within) the inputs are combined
  by summing their ``counts`` and, if any non-empty input specifies
  ``log_weights``, computing the log of the count-weighted average of the
  importance weights in each bucket. When combined with rounding up
  ``privacy_loss`` values, this can significantly reduce the memory footprint of
  storing samples.

  Empty inputs (``num_samples == 0``) act as identity elements with wildcard
  ``support_bound``: merging an empty input with non-empty inputs adopts the
  ``support_bound`` of the non-empty inputs, and calling
  ``merge_privacy_loss_samples()`` with no arguments returns an empty
  :class:`PrivacyLossSamples` accumulator.

  Args:
    *samples: Zero or more :class:`PrivacyLossSamples` instances whose non-empty
      inputs share the same ``support_bound``. These samples are assumed to come
      from the same distribution (that is, the same mechanism, same hockey-stick
      divergence direction, and same proposal distribution if importance
      sampling is used).

  Returns:
    A :class:`PrivacyLossSamples` with unique sorted ``privacy_loss`` values,
    summed ``counts``, and (if any non-empty input had ``log_weights``)
    count-weighted average ``log_weights``.

  Raises:
    ValueError: If non-empty inputs have different ``support_bound`` values.
  """
  losses = [np.asarray(s.privacy_loss, dtype=float) for s in samples]
  non_empty = [s for s, loss in zip(samples, losses) if len(loss) > 0]
  if not non_empty:
    return PrivacyLossSamples(
        privacy_loss=np.array([], dtype=float),
        counts=np.array([], dtype=int),
        support_bound=1.0,
    )

  if len({s.support_bound for s in non_empty}) > 1:
    raise ValueError(
        'Cannot merge PrivacyLossSamples with different support_bound values.'
    )

  privacy_loss = np.concatenate(losses)
  counts = np.concatenate([
      np.ones(len(loss), dtype=int)
      if s.counts is None or len(loss) == 0
      else np.asarray(s.counts)
      for s, loss in zip(samples, losses)
  ])
  unique_loss, inverse_indices = np.unique(privacy_loss, return_inverse=True)
  merged_counts = np.zeros(len(unique_loss), dtype=counts.dtype)
  np.add.at(merged_counts, inverse_indices, counts)

  if all(s.log_weights is None for s in non_empty):
    merged_log_weights = None
  else:
    log_weights = np.concatenate([
        np.zeros(len(loss), dtype=float)
        if s.log_weights is None
        else np.asarray(s.log_weights, dtype=float)
        for s, loss in zip(samples, losses)
    ])
    with np.errstate(divide='ignore', invalid='ignore'):
      log_weighted_counts = log_weights + np.log(counts)
      log_sum_weights = np.full(len(unique_loss), -np.inf, dtype=float)
      np.logaddexp.at(log_sum_weights, inverse_indices, log_weighted_counts)
      merged_log_weights = log_sum_weights - np.log(merged_counts)

  return PrivacyLossSamples(
      privacy_loss=unique_loss,
      counts=merged_counts,
      log_weights=merged_log_weights,
      support_bound=non_empty[0].support_bound,
  )


def _convert_to_accountant(
    dp_events: DpEventOrAccountant,
) -> dp_accounting.pld.PLDAccountant:
  """Converts DpEventOrAccountant to a PLDAccountant."""
  if isinstance(dp_events, dp_accounting.dp_event.DpEvent):
    return dp_accounting.pld.PLDAccountant().compose(dp_events)
  elif isinstance(dp_events, dp_accounting.pld.PLDAccountant):
    return dp_events
  else:
    raise ValueError('Unsupported DpEventOrAccountant type.')


def _kl(q: npt.ArrayLike, p: npt.ArrayLike) -> np.ndarray:
  """KL divergence between Bernoulli(q) and Bernoulli(p), elementwise."""
  q, p = np.asarray(q, dtype=float), np.asarray(p, dtype=float)
  # The two terms nearly cancel when q and p are both small, so the second is
  # computed with log1p to retain full relative precision.
  with np.errstate(divide='ignore', invalid='ignore'):
    kl = q * np.log(q / p) + (1 - q) * (np.log1p(-q) - np.log1p(-p))
  return np.where(q == p, 0.0, kl)


def _hoeffding_bound(
    num_samples: npt.ArrayLike,
    tau: float,
    delta: float,
    support_bound: npt.ArrayLike = 1.0,
) -> np.ndarray:
  """Bound on prob that sample mean <= delta if true mean > tau * delta.

  Fact 4.2 of https://arxiv.org/pdf/2412.16802, applied to samples in
  ``[0, support_bound]`` by rescaling them to ``[0, 1]``.

  Args:
    num_samples: The number of i.i.d. samples.
    tau: The ratio of the true mean to ``delta``, at least 1.
    delta: The threshold on the sample mean.
    support_bound: An upper bound on the samples.

  Returns:
    The KL-Hoeffding bound on the probability, elementwise in ``num_samples``
    and ``support_bound``.
  """
  _validate.in_range(1, np.inf, tau=tau)
  rescaled_delta = delta / np.asarray(support_bound)
  # A true mean above support_bound is impossible, so where tau * delta exceeds
  # it the bound is 0 (the KL is infinite).
  kl = _kl(rescaled_delta, np.minimum(tau * rescaled_delta, 1.0))
  return np.exp(-np.asarray(num_samples) * kl)


def get_overall_delta(
    num_samples: npt.ArrayLike,
    base_delta: float,
    support_bound: npt.ArrayLike = 1.0,
) -> float:
  """The delta we can formally report using Monte Carlo verification.

  In more detail, if we use num_samples samples to verify that a mechanism
  satisfies (epsilon, base_delta)-DP, then we can formally report that the
  mechanism satisfies (epsilon, overall_delta)-DP.

  This method assumes we are doing many Monte Carlo verifications of different
  ordered mechanisms, and then picking the highest-utility mechanism that meets
  our target privacy guarantee, as in Appendix A of
  https://arxiv.org/abs/2602.09338. If we are only verifying one mechanism
  (which is undesirable in practice), a tighter bound is possible.

  The verifications may use different numbers of samples and support bounds,
  passed as arrays with one entry per verification. Each verification is then
  wrong with a probability computed from its own number of samples and support
  bound, while the privacy loss after a wrong verification is bounded by the
  largest support bound.

  Args:
    num_samples: The number of samples used in each Monte Carlo verification.
    base_delta: The base_delta such that we use the samples to verify that each
      mechanism satisfies (epsilon, base_delta)-DP.
    support_bound: An upper bound on each (weighted) sample of the hockey-stick
      divergence, in (base_delta, 1], for each verification. This is 1 for
      standard Monte Carlo estimation, and can be much smaller with importance
      sampling, in which case fewer samples are needed. Since the true delta is
      the mean of the samples, it is also at most support_bound, so for a single
      support bound the result equals ``support_bound *
      get_overall_delta(num_samples, base_delta / support_bound)``.

  Returns:
    overall_delta such that we can report the end-to-end pipeline of Monte Carlo
    verification and then running the best verified mechanism is (epsilon,
    overall_delta)-DP.
  """
  _validate.in_range(0, 1, closed='right', base_delta=base_delta)
  _validate.positive(num_samples=num_samples)
  # support_bound > 1 means the importance sampling proposal is worse than plain
  # Monte Carlo (use support_bound=1 and unweighted samples instead).
  _validate.in_range(base_delta, 1, closed='right', support_bound=support_bound)
  max_support_bound = float(np.max(support_bound))

  def overall_delta_from_tau(tau):
    # With probability at most q the first verification that should fail
    # passes instead (so q is a maximum, not a union bound), in which case we
    # only know the true delta is at most the largest support bound.
    q = np.max(_hoeffding_bound(num_samples, tau, base_delta, support_bound))
    return tau * base_delta + q * (max_support_bound - tau * base_delta)

  best_tau = scipy.optimize.minimize_scalar(
      overall_delta_from_tau,
      bounds=(1, max_support_bound / base_delta),
      method='bounded',
  ).x
  return min(overall_delta_from_tau(best_tau), max_support_bound)


def minimum_samples_to_calibrate(
    base_delta: float, target_delta: float, support_bound: float = 1.0
) -> int:
  """The minimum number of samples needed to calibrate to target_delta.

  Args:
    base_delta: The base_delta such that we use Monte Carlo verification to
      check if each mechanism satisfies (epsilon, base_delta)-DP.
    target_delta: The value such that we want to report the overall mechanism of
      Monte Carlo verification and then running the best verified mechanism is
      (epsilon, target_delta)-DP.
    support_bound: An upper bound on each (weighted) sample of the hockey-stick
      divergence. See :func:`get_overall_delta`.

  Returns:
    The minimum number of samples needed to calibrate to target_delta.
  """
  num_samples = minimum_samples_per_verification(
      base_delta, target_delta, [support_bound]
  )
  return int(num_samples[0])


def minimum_samples_per_verification(
    base_delta: float, target_delta: float, support_bounds: Sequence[float]
) -> np.ndarray:
  """The numbers of samples per verification needed to calibrate.

  This is :func:`minimum_samples_to_calibrate` for verifications with different
  support bounds: the returned numbers of samples minimize their total subject
  to :func:`get_overall_delta` being at most ``target_delta``.

  Args:
    base_delta: The base_delta such that we use Monte Carlo verification to
      check if each mechanism satisfies (epsilon, base_delta)-DP.
    target_delta: The value such that we want to report the overall mechanism of
      Monte Carlo verification and then running the best verified mechanism is
      (epsilon, target_delta)-DP.
    support_bounds: An upper bound on each (weighted) sample of the hockey-stick
      divergence, for each verification. See :func:`get_overall_delta`.

  Returns:
    The number of samples for each verification.
  """
  _validate.in_range(0, 1, closed='right', base_delta=base_delta)
  _validate.in_range(base_delta, 1, closed='right', target_delta=target_delta)
  _validate.in_range(
      target_delta, 1, closed='right', support_bounds=support_bounds
  )
  support_bounds = np.asarray(support_bounds, dtype=float)
  max_support_bound = np.max(support_bounds)

  def samples_from_tau(tau):
    # Solving the bound of get_overall_delta for the largest acceptable
    # probability q of a wrong verification, each verification needs
    # ln(1 / q) / KL samples for the KL-Hoeffding bound to reach q.
    threshold = tau * base_delta
    q = (target_delta - threshold) / (max_support_bound - threshold)
    rescaled_delta = base_delta / support_bounds
    kl = _kl(rescaled_delta, np.minimum(tau * rescaled_delta, 1.0))
    with np.errstate(divide='ignore'):
      return -np.log(q) / kl

  # The sample counts blow up at both ends: at tau = 1 the KL vanishes and at
  # tau = target_delta / base_delta no wrong verification can be tolerated.
  best_tau = scipy.optimize.minimize_scalar(
      lambda tau: np.sum(samples_from_tau(tau)),
      bounds=(1, target_delta / base_delta),
      method='bounded',
  ).x
  # A small margin absorbs the numerical optimization here and in
  # get_overall_delta; the loop is a safeguard that should not trigger.
  margin = 1 + 1e-6
  num_samples = np.ceil(samples_from_tau(best_tau) * margin).astype(int)
  while (
      get_overall_delta(num_samples, base_delta, support_bounds) > target_delta
  ):
    num_samples = np.ceil(num_samples * margin).astype(int)
  return num_samples


def get_base_delta(
    num_samples: npt.ArrayLike,
    target_delta: float,
    support_bound: npt.ArrayLike = 1.0,
) -> float:
  """The base_delta for Monte Carlo verification to achieve target_delta.

  In more detail, if we use num_samples samples to verify that a mechanism
  satisfies (epsilon, base_delta)-DP, then we can formally report that the
  mechanism satisfies (epsilon, target_delta)-DP.

  This method assumes we are doing many Monte Carlo verifications of different
  ordered mechanisms, and then picking the highest-utility mechanism that meets
  our target privacy guarantee. If we are only verifying one mechanism (which
  requires some chance of an empty output which is usually undesirable in
  practice), a tighter bound is possible.

  Args:
    num_samples: The number of samples used in each Monte Carlo verification.
    target_delta: The value such that we want to report the overall mechanism of
      Monte Carlo verification and then running the best verified mechanism is
      (epsilon, target_delta)-DP.
    support_bound: An upper bound on each (weighted) sample of the hockey-stick
      divergence, for each verification. See :func:`get_overall_delta`.

  Returns:
    The base_delta such that we use Monte Carlo verification to check if each
    mechanism satisfies (epsilon, base_delta)-DP.
  """
  _validate.positive(num_samples=num_samples)
  _validate.in_range(0, 1, closed='right', target_delta=target_delta)
  _validate.in_range(
      target_delta, 1, closed='right', support_bound=support_bound
  )

  def _excess_delta(base_delta):
    return (
        get_overall_delta(num_samples, base_delta, support_bound) - target_delta
    )

  # overall_delta is increasing in base_delta and exceeds target_delta at
  # base_delta = target_delta, so a valid base_delta exists iff the excess is
  # negative for some smaller base_delta.
  lower = target_delta
  while _excess_delta(lower) >= 0:
    lower *= 1e-3
    if lower < 1e-30 * target_delta:
      raise ValueError(
          'Failed to find a valid base_delta. num_samples may be too small.'
      )
  xtol = 1e-6 * target_delta
  base_delta = scipy.optimize.brentq(
      _excess_delta, lower, target_delta, xtol=xtol
  )
  # The root is bracketed to within xtol; step down until conservatively valid.
  while _excess_delta(base_delta) > 0:
    base_delta -= xtol
  return base_delta


def delta_from_epsilon_and_samples(
    epsilon: float,
    samples: PrivacyLossSamples,
    other_event: DpEventOrAccountant | None = None,
) -> float:
  """Calculate the delta parameter for a given epsilon and samples.

  Args:
    epsilon: The epsilon parameter of the DP guarantee.
    samples: Samples from the privacy loss distribution.
    other_event: An optional DpEvent or PrivacyAccountant object. If ``None``,
      we are just computing the delta parameter for the event whose samples are
      given by samples. If an accountant is given, the method returns the
      estimate for Monte Carlo accounting of the composition of the event whose
      samples are given by samples, and other_event. Cannot be combined with
      importance-weighted samples.

  Returns:
    The delta parameter given by Monte Carlo estimation of the hockey-stick
    divergence.
  """
  _validate.non_negative(epsilon=epsilon)
  if other_event is not None and samples.log_weights is not None:
    raise ValueError('other_event cannot be combined with log_weights.')
  privacy_loss = np.asarray(samples.privacy_loss)
  if other_event is None:
    estimands = -np.expm1(np.minimum(epsilon - privacy_loss, 0.0))
    if samples.log_weights is not None:
      # Combine in log space: a zero estimand with a huge weight is 0, not nan.
      with np.errstate(divide='ignore'):
        estimands = np.exp(np.log(estimands) + samples.log_weights)
  else:
    other_event = _convert_to_accountant(other_event)
    # TODO: Cite an external derivation for this formula.
    # PLDAccountant.get_delta also accepts an array of epsilons, which is far
    # faster than one call per sample, but requires them in ascending order. It
    # returns the scalar 1 if the accountant contains a non-DP event.
    epsilons = epsilon - privacy_loss
    order = np.argsort(epsilons, kind='stable')
    sorted_deltas = np.broadcast_to(
        other_event.get_delta(epsilons[order]), epsilons.shape
    )
    estimands = np.empty_like(sorted_deltas)
    estimands[order] = sorted_deltas
  return float(np.average(estimands, weights=samples.counts))


def _resolve_base_delta(
    delta: float,
    base_delta: float | None,
    positive_samples: Iterable[PrivacyLossSamples],
    negative_samples: Iterable[PrivacyLossSamples | None] | None,
) -> tuple[float, Callable[[PrivacyLossSamples], None] | None]:
  """Resolves an optional base_delta to a float and a lazy sample validator.

  When ``base_delta`` is ``None`` (allowed for ``Sequence`` inputs), computes it
  eagerly from all samples; otherwise validates the caller-supplied
  ``base_delta``.

  Args:
    delta: Target delta parameter of the DP guarantee.
    base_delta: Optional verification threshold in ``(0, delta)``.
    positive_samples: Positive-case privacy loss samples.
    negative_samples: Optional negative-case privacy loss samples.

  Returns:
    ``(resolved_base_delta, validate_sample)``, where ``resolved_base_delta``
    is the computed or validated threshold and ``validate_sample`` is a
    per-sample validator for non-``Sequence`` iterables (or ``None`` for
    ``Sequence`` inputs).
  """
  if isinstance(positive_samples, Sequence) and (
      negative_samples is None or isinstance(negative_samples, Sequence)
  ):
    # Eager path (Sequences): all sample counts and support bounds are known up
    # front, so compute or validate base_delta once across the full sweep; no
    # per-sample validator is needed during iteration.
    all_samples = [
        s
        for s in itertools.chain(positive_samples, negative_samples or ())
        if s is not None
    ]
    counts = [s.num_samples for s in all_samples]
    bounds = [s.support_bound for s in all_samples]
    if base_delta is None:
      # TODO: Support a per-hyperparameter base_delta.
      return get_base_delta(counts, delta, bounds), None
    if get_overall_delta(counts, base_delta, bounds) > delta:
      raise ValueError(
          f'base_delta={base_delta} is too large to achieve target'
          f' delta={delta} for the given samples.'
      )
    return base_delta, None

  # Lazy path (non-Sequence iterables): unconsumed samples cannot be inspected
  # up front, so require an explicit base_delta and validate each distinct
  # (num_samples, support_bound) jointly with all previously seen specs as
  # samples are yielded.
  if base_delta is None:
    raise ValueError(
        'base_delta must be provided when positive_samples or'
        ' negative_samples is not a Sequence.'
    )
  seen_specs: set[tuple[float, float]] = set()

  def _validate_sample(sample: PrivacyLossSamples) -> None:
    spec = (float(sample.num_samples), float(sample.support_bound))
    if spec not in seen_specs:
      seen_specs.add(spec)
      counts, bounds = zip(*seen_specs)
      if get_overall_delta(counts, base_delta, bounds) > delta:
        raise ValueError(
            f'base_delta={base_delta} is too large to achieve target'
            f' delta={delta} for the given samples.'
        )

  return base_delta, _validate_sample


def perform_calibration_from_samples(
    epsilon: float,
    delta: float,
    *,
    positive_samples: Iterable[PrivacyLossSamples],
    negative_samples: Iterable[PrivacyLossSamples | None] | None = None,
    other_event: (
        DpEventOrAccountant | Iterable[DpEventOrAccountant] | None
    ) = None,
    base_delta: float | None = None,
) -> tuple[bool, int | float]:
  r"""Perform calibration to find highest-utility parameter for DP target.

  This is Algorithm 5 in https://arxiv.org/pdf/2602.09338.

  In particular, this method assumes we have chosen a sweep of a hyperparameter
  (such as noise multiplier), for each value in the sweep independently
  generated some number of samples, and now want to find the highest-utility
  hyperparameter (e.g. the lowest noise multiplier or highest number of training
  iterations in DP-SGD) we can use and still report end-to-end
  (epsilon, delta)-DP using Monte Carlo verification.

  The sample inputs can be passed as lazy iterators (such as generator
  expressions) so samples are generated on the fly and iteration stops at the
  first hyperparameter value that fails verification without materializing the
  remaining values. ``positive_samples``, ``negative_samples`` (when not
  ``None``), and ``other_event`` (when an iterable) must have the same length
  (verified upfront for sequences, and when iteration finishes for lazy
  iterators).

  We assume that the samples are ordered from highest to lowest privacy of the
  hyperparameters, i.e. lowest to highest delta at a fixed epsilon
  (or vice-versa), even though the privacy parameters may not be explicitly
  known. e.g., in the example of calibrating the noise multiplier for
  DP-BandMF, we would order the samples from highest to lowest noise multiplier,
  even if we may not know the exact (epsilon, delta)-DP guarantee for each noise
  multiplier.

  When ``positive_samples`` and ``negative_samples`` are sequences, tail bounds
  are computed (when ``base_delta`` is ``None``) or validated (when
  ``base_delta`` is provided) eagerly across every entry in the sweep. When
  either is a non-``Sequence`` iterable, ``base_delta`` must be provided
  explicitly because this method cannot inspect unconsumed future elements
  without exhausting the iterator; the caller is responsible for ensuring that
  :func:`get_overall_delta` over the full sweep (including unconsumed entries)
  is at most ``delta``, e.g., via :func:`minimum_samples_per_verification` or
  :func:`get_base_delta`, although this method will still raise an error if an
  inconsistency is detected during lazy evaluation.

  Example Usage (calibrating a Gaussian mechanism lazily):
    >>> epsilon, delta = 4.0, 1e-3
    >>> num_samples = 1_000_000
    >>> nm_sweep = [2.0, 1.0, 0.5]
    >>> positive_samples = (
    ...   PrivacyLossSamples(
    ...     np.random.normal(loc=0.5 / nm ** 2, size=num_samples)
    ...   )
    ...   for nm in nm_sweep
    ... )
    >>> passes_verification, best_nm_index = perform_calibration_from_samples(
    ...   epsilon,
    ...   delta,
    ...   positive_samples=positive_samples,
    ...   base_delta=get_base_delta(num_samples, delta),
    ... )
    >>> if passes_verification:
    ...   print(nm_sweep[best_nm_index])
    1.0

  Args:
    epsilon: The epsilon parameter of the target DP guarantee.
    delta: The delta parameter of the target DP guarantee.
    positive_samples: Privacy loss samples from the positive case, one
      :class:`PrivacyLossSamples` for each hyperparameter value. May be a lazy
      iterable or iterator.
    negative_samples: Optional privacy loss samples from the negative case, one
      for each hyperparameter value. If ``None``, this means we assume the
      positive case has a worse DP guarantee than the negative case, so we only
      need to do accounting for the positive case. Individual entries may also
      be ``None``, meaning the negative case is known (e.g. from an analytic
      bound) to have delta at most the base delta that the positive case is
      verified against, see :func:`get_base_delta`, so only the positive case is
      checked for it.
    other_event: Optional ``DpEvent`` or ``PLDAccountant`` or iterable thereof.
      To compose multiple events for a single hyperparameter value, use
      ``ComposedDpEvent``. For brevity, we below refer to ``other_event`` as if
      it is a ``DpEvent``, though passing an accountant is equivalent:

      - If ``other_event`` is ``None``, we calibrate the single event
        corresponding to the privacy loss samples.
      - If ``other_event`` is a single ``DpEvent``, we calibrate the composition
        of the mechanism whose privacy loss samples we computed with
        ``other_event``, assuming ``other_event`` is fixed across the sweep.
      - If ``other_event`` is an iterable of ``DpEvent`` objects, it yields one
        event per hyperparameter value, corresponding to composition with an
        event that varies with the calibrated hyperparameter (for example,
        ``[GaussianDpEvent(sigma_1), GaussianDpEvent(sigma_2)]``).

      Cannot be combined with importance-weighted samples.
    base_delta: Optional verification threshold in ``(0, delta)``. Required when
      ``positive_samples`` or ``negative_samples`` is not a ``Sequence``. For
      lazy iterators, only consumed entries can be checked without exhausting
      the iterator, so the caller is responsible for ensuring
      :func:`get_overall_delta` over the full sweep (including unconsumed future
      entries) is at most ``delta``, e.g., via
      :func:`minimum_samples_per_verification` or :func:`get_base_delta`. If
      ``None`` (for ``Sequence`` inputs), computed automatically from the
      samples.

  Returns:
    Either ``(True, i)``, or ``(False, base_delta)``. If there is an associated
    set of hyperparameters and ``(True, i)`` is returned, ``i`` is the index of
    the highest-utility hyperparameter we can use while satisfying the target
    :math:`(\varepsilon, \delta)`-DP guarantee. If ``(False, base_delta)`` is
    returned, we should fall back to a mechanism that is known to be
    :math:`(\varepsilon, \text{base\_delta})`-DP (i.e., one that can be
    calibrated without Monte Carlo verification).
  """  # fmt: skip
  _validate.non_negative(epsilon=epsilon)
  _validate.in_range(0, 1, closed='right', delta=delta)
  if base_delta is not None:
    _validate.in_range(0, delta, closed='neither', base_delta=base_delta)

  seq_lengths = [
      len(x)
      for x in (positive_samples, negative_samples, other_event)
      if isinstance(x, Sequence)
  ]
  if seq_lengths:
    if min(seq_lengths) == 0:
      raise ValueError('Input sequences must be non-empty.')
    if len(set(seq_lengths)) > 1:
      raise ValueError('Input sequences must have the same length.')

  threshold, validate_sample = _resolve_base_delta(
      delta, base_delta, positive_samples, negative_samples
  )

  def _passes(
      sample: PrivacyLossSamples,
      accountant: dp_accounting.pld.PLDAccountant | None,
  ) -> bool:
    if validate_sample is not None:
      validate_sample(sample)
    return (
        delta_from_epsilon_and_samples(epsilon, sample, accountant) <= threshold
    )

  neg_iter = iter(negative_samples) if negative_samples is not None else None
  if isinstance(other_event, Iterable):
    other_iter = (_convert_to_accountant(event) for event in other_event)
    fixed_accountant = None
  else:
    other_iter = None
    fixed_accountant = (
        _convert_to_accountant(other_event) if other_event is not None else None
    )

  sentinel = object()
  last_passed_index = -1
  for i, pos_sample in enumerate(positive_samples):
    if other_iter is not None:
      try:
        accountant = next(other_iter)
      except StopIteration as e:
        raise ValueError('Input iterables must have the same length.') from e
    else:
      accountant = fixed_accountant

    if not _passes(pos_sample, accountant):
      return (True, i - 1) if i > 0 else (False, threshold)

    if neg_iter is not None:
      try:
        neg_sample = next(neg_iter)
      except StopIteration as e:
        raise ValueError('Input iterables must have the same length.') from e
      if neg_sample is not None and not _passes(neg_sample, accountant):
        return (True, i - 1) if i > 0 else (False, threshold)

    last_passed_index = i

  if (
      other_iter is not None and next(other_iter, sentinel) is not sentinel
  ) or (neg_iter is not None and next(neg_iter, sentinel) is not sentinel):
    raise ValueError('Input iterables must have the same length.')
  if last_passed_index < 0:
    raise ValueError('Expected non-empty sample iterables.')
  return True, last_passed_index
