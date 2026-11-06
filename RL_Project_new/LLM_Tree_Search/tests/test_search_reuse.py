"""CPU regressions for reusing an in-memory search tree, without a language model."""

import copy
import json

import numpy as np
import pytest

from tsllm.mcts.tree import MCTS


class TinyEnv:
    mcts_mode = "play_with_bot_mode"
    sep = " "

    def __init__(self, depth=1, winner=1):
        self.depth = depth
        self.winner = winner
        self.actions = []

    @property
    def legal_actions(self):
        if len(self.actions) == self.depth:
            return []
        return [
            {"action": "A", "prob": 0.75, "num_token": 1},
            {"action": "B", "prob": 0.25, "num_token": 1},
        ]

    @property
    def answer(self):
        return " ".join(self.actions)

    def get_state(self):
        return "Q " + "".join(action + self.sep for action in self.actions)

    def copy(self):
        return copy.deepcopy(self)

    def step(self, action, update_legal_action=True):
        assert len(self.actions) < self.depth
        assert action in {"A", "B"}
        self.actions.append(action)
        done = len(self.actions) == self.depth
        return self.get_state(), 0.0, done, False, {"winner": self.winner}


class TinyCritic:
    def __init__(self):
        self.calls = []

    def __call__(self, states):
        self.calls.append(list(states))
        return np.array([0.8 if s.rstrip().endswith("A") else 0.2 for s in states])


@pytest.mark.parametrize("reuse", [False, True])
@pytest.mark.parametrize("sample", [False, True])
@pytest.mark.parametrize("winner", [1, 2])
def test_answer_search_preserves_existing_tree(reuse, sample, winner, tmp_path):
    env = TinyEnv(winner=winner)
    critic = TinyCritic()
    search = MCTS({"num_simulations": 2, "no_terminal_reward": False})
    expected = winner == 1
    root = None
    previous_visits = 0
    if reuse:
        assert search.try_search_right_answer(env, critic, sample=sample) is expected
        root = search.root
        children = dict(root.children)
        previous_visits = root.visit_count
        # Require the second call to discover an answer, not rely on the old set.
        search.answers.clear()

    output = tmp_path / "tree.json"
    assert search.try_search_right_answer(
        env, critic, sample=sample, save_path=str(output)
    ) is expected
    if reuse:
        assert search.root is root
        assert all(search.root.children[a] is child for a, child in children.items())
    assert search.root.visit_count > previous_visits
    assert len(critic.calls) == 1
    assert env.answer == ""
    assert json.loads(output.read_text())["info"]["visit_cnt"] == search.root.visit_count


@pytest.mark.parametrize("reuse", [False, True])
@pytest.mark.parametrize("depth", [1, 2])
def test_beam_search_preserves_expanded_tree(reuse, depth):
    env = TinyEnv(depth=depth)
    critic = TinyCritic()
    search = MCTS({})
    root = None
    if reuse:
        initial = search.beam_search(
            env, beam_size=2, max_step=depth, policy_forward_fn=critic
        )
        root = search.root
        children = dict(root.children)
        critic_calls = len(critic.calls)

    result = search.beam_search(
        env, beam_size=2, max_step=depth, policy_forward_fn=critic
    )

    expected_texts = {"A", "B"} if depth == 1 else {"A A", "B A"}
    assert {item["text"] for item in result} == expected_texts
    assert all(
        item["value"] == (0.8 if item["text"].endswith("A") else 0.2)
        for item in result
    )
    assert env.answer == ""
    if reuse:
        assert search.root is root
        assert all(search.root.children[a] is child for a, child in children.items())
        assert len(critic.calls) == critic_calls
        assert {item["text"] for item in result} == {item["text"] for item in initial}


def test_beam_search_continues_a_partially_expanded_mcts_tree():
    env = TinyEnv(depth=2)
    critic = TinyCritic()
    search = MCTS({"num_simulations": 2})
    search.get_next_action(env, critic, sample=False)
    root = search.root
    expanded_children = dict(root.children["A"].children)
    assert expanded_children
    assert root.children["B"].is_leaf()
    critic_calls = len(critic.calls)

    result = search.beam_search(env, beam_size=2, max_step=2, policy_forward_fn=critic)

    assert {item["text"] for item in result} == {"A A", "B A"}
    assert search.root is root
    assert all(root.children["A"].children[a] is c for a, c in expanded_children.items())
    assert not root.children["B"].is_leaf()
    assert len(critic.calls) == critic_calls + 1
    assert env.answer == ""


@pytest.mark.parametrize("winner", [1, 2])
def test_answer_search_noise_does_not_leak_between_calls(monkeypatch, winner):
    env = TinyEnv(winner=winner)
    critic = TinyCritic()
    search = MCTS(
        {"num_simulations": 2, "no_terminal_reward": False, "root_noise_weight": 0.5}
    )
    monkeypatch.setattr(np.random, "dirichlet", lambda alpha: np.array([0.05, 0.95]))
    simulate = search._simulate
    observed_priors = []

    def observe_simulation(root, *args):
        observed_priors.append([child.prior_p for child in root.children.values()])
        return simulate(root, *args)

    monkeypatch.setattr(search, "_simulate", observe_simulation)
    for sample in [True, True, False]:
        observed_priors.clear()
        search.answers.clear()
        assert search.try_search_right_answer(env, critic, sample=sample) is (winner == 1)
        expected = [0.4, 0.6] if sample else [0.75, 0.25]
        assert observed_priors
        for priors in observed_priors:
            assert priors == pytest.approx(expected)
        assert [c.prior_p for c in search.root.children.values()] == [0.75, 0.25]


@pytest.mark.parametrize("failure_source", ["environment", "critic"])
def test_answer_search_restores_priors_after_failure(monkeypatch, failure_source):
    env = TinyEnv(depth=2)
    critic = TinyCritic()
    search = MCTS({"num_simulations": 2, "no_terminal_reward": False})
    monkeypatch.setattr(np.random, "dirichlet", lambda alpha: np.array([0.05, 0.95]))

    def fail(*args, **kwargs):
        raise RuntimeError("search failed")

    with monkeypatch.context() as failure:
        if failure_source == "environment":
            failure.setattr(TinyEnv, "step", fail)
            failing_critic = critic
        else:
            def failing_critic(states):
                if critic.calls:
                    fail()
                return critic(states)

        with pytest.raises(RuntimeError, match="search failed"):
            search.try_search_right_answer(env, failing_critic, sample=True)

    root = search.root
    assert [c.prior_p for c in root.children.values()] == [0.75, 0.25]
    assert search.try_search_right_answer(env, critic, sample=False)
    assert search.root is root
    assert env.answer == ""


def test_unsampled_answer_search_preserves_existing_priors():
    env = TinyEnv()
    critic = TinyCritic()
    search = MCTS({"num_simulations": 1, "no_terminal_reward": False})
    search.try_search_right_answer(env, critic, sample=False)
    search.root.children["A"].prior_p = 0.6
    search.root.children["B"].prior_p = 0.4

    assert search.try_search_right_answer(env, critic, sample=False)

    assert [c.prior_p for c in search.root.children.values()] == [0.6, 0.4]
