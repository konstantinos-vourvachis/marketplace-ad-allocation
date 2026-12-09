import numpy as np

from adalloc.features import elig_from_mask
from adalloc.simulator import logging_probs


def test_every_eligible_action_has_positive_probability(world, logs):
    A = world.n_arms
    elig = elig_from_mask(logs["eligible_mask"], A)
    P = logging_probs(world, logs["session_depth"].to_numpy(), elig)
    assert np.allclose(P.sum(1), 1.0)
    assert (P[elig] > 0).all() and (P[~elig] == 0).all()
    floor = world.spec["logging_policy"]["uniform_mix"] / elig.sum(1)
    assert (P[elig] >= np.repeat(floor, elig.sum(1)) - 1e-12).all()


def test_logged_rows(world, logs):
    A = world.n_arms
    elig = elig_from_mask(logs["eligible_mask"], A)
    a = logs["action"].to_numpy()
    assert elig[np.arange(len(a)), a].all(), "chosen action must be eligible"
    assert (elig[:, 0]).all(), "organic is always eligible"
    assert ((logs["propensity"] > 0) & (logs["propensity"] <= 1)).all()
    P = logging_probs(world, logs["session_depth"].to_numpy(), elig)
    assert np.allclose(P[np.arange(len(a)), a], logs["propensity"].to_numpy())
    assert (logs["n_eligible"] == elig.sum(1)).all()


def test_logged_action_frequencies_match_propensities(world, logs):
    """Randomization check: sum of logged indicators ~ sum of propensities per arm."""
    A = world.n_arms
    elig = elig_from_mask(logs["eligible_mask"], A)
    P = logging_probs(world, logs["session_depth"].to_numpy(), elig)
    obs = np.bincount(logs["action"].to_numpy(), minlength=A)
    exp = P.sum(0)
    var = (P * (1 - P)).sum(0)
    ok = exp > 50
    assert (np.abs(obs[ok] - exp[ok]) < 5 * np.sqrt(var[ok])).all()
