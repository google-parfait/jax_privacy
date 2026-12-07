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

"""Experimental utilities for handling variable batch sizes."""

import numpy as np


def optimal_physical_batch_sizes(
    batch_sizes: list[int], num_compilations: int
) -> set[int]:
  r"""Find a set of compiled batch sizes that minimizes wasted compute.

  Given a list of batch sizes :math:`B_1, \dots, B_n` and a compilation budget,
  :math:`C`, this function finds compiled batch sizes :math:`M_1, \dots, M_C`
  that minimize the following objective:

  .. math::

    L(M_1, \dots, M_C) = \sum_{i=1}^n \min_{j : M_j \geq B_i} (M_j - B_i)

  The term :math:`M_j - B_i` in this objective represents the wasted compute for
  evaluating gradients for a batch of size :math:`M_j` when the true batch size
  is :math:`B_i`.

  The time complexity of this function is :math:`O(C \cdot b^2)` where
  :math:`b` is the number of unique batch sizes in the list, with the inner
  minimization over candidate sizes vectorized.

  Args:
    batch_sizes: A list of non-negative integers :math:`B_1, \dots, B_n`.
    num_compilations: A non-negative integer representing the number of unique
      batch sizes to return (and compile downstream functions for).

  Returns:
    A set of integers.

  Raises:
    ValueError: If ``num_compilations`` is less than 1 or exceeds the number of
      unique batch sizes.
  """
  unique = sorted(set(batch_sizes))
  sizes = np.array(unique, dtype=np.int64)
  num_unique = sizes.size
  if not 1 <= num_compilations <= num_unique:
    raise ValueError(
        f'num_compilations={num_compilations} must be in [1, {num_unique}], '
        'the number of unique batch sizes.'
    )

  # costs[p] is the optimal cost of covering the p + 1 smallest batch sizes
  # with the current number of compilations, the largest being ``sizes[p]``.
  # Starting from one compilation, each round adds one more compilation:
  #   new_costs[p] = min_{k < p} (p - k) * sizes[p] + costs[k],
  # where k is the index of the next-smaller compiled size. Only k at which the
  # previous round was feasible (k >= round - 2) are considered.
  costs = sizes * np.arange(1, num_unique + 1)
  choices = []
  for round_index in range(2, num_compilations + 1):
    first = round_index - 2
    new_costs = np.zeros_like(costs)
    choice = np.zeros(num_unique, dtype=np.int64)
    for p in range(first + 1, num_unique):
      candidates = np.arange(first, p)
      totals = (p - candidates) * sizes[p] + costs[first:p]
      best = int(np.argmin(totals))  # The first minimizer, as a strict < would.
      new_costs[p] = totals[best]
      choice[p] = first + best
    costs = new_costs
    choices.append(choice)

  p = num_unique - 1
  solution = [unique[p]]
  for choice in reversed(choices):
    p = int(choice[p])
    solution.append(unique[p])
  return set(solution)
