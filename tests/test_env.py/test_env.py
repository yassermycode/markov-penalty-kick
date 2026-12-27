# ==========================================
#  Tests de Validation : MarkovPenaltyKick
# ==========================================
import random
import numpy as np
from env.penalty_env import (
    Environment,
    Agent,
    All_States,
    Actions_T,
    Actions_G,
    Terminal,
    build_transitions,
    build_uniform_policy,
)


def test_transition_probabilities_sum_to_one():
    Transitions = build_transitions(p_acc=0.75)
    for key, outcomes in Transitions.items():
        total_prob = sum(p for _, p in outcomes)
        assert np.isclose(total_prob, 1.0), f"Somme != 1 pour {key} : {total_prob}"


def test_manual_sanity_checks():
    Transitions = build_transitions(p_acc=0.75)

    # Cas 1 : s=(+2, 0), Tireur="SHOOT", Gardien="RIGHT" (d'_G = +1)
    # Attendu : 0.75 * 0.55 + 0.125 * 0.15 + 0.125 * 0 = 0.43125
    outcomes = dict(Transitions[((2, 0), "SHOOT", "RIGHT")])
    assert np.isclose(outcomes["BUT"], 0.43125), f"Attendu 0.43125, obtenu {outcomes['BUT']}"

    # Cas 2 : Bord d_T=+3, d_G=0, Tireur="SHOOT", Gardien="STAY" (d'_G = 0)
    # Attendu : 0.875 * 0 + 0.125 * 0.85 = 0.10625
    outcomes_edge = dict(Transitions[((3, 0), "SHOOT", "STAY")])
    assert np.isclose(outcomes_edge["BUT"], 0.10625), f"Attendu 0.10625, obtenu {outcomes_edge['BUT']}"


def test_random_episodes_and_horizon():
    random.seed(42)
    np.random.seed(42)

    Transitions = build_transitions(p_acc=0.75)
    env = Environment(All_States, Actions_T, Actions_G, Transitions, horizon=10)
    tireur = Agent("T", Actions_T, build_uniform_policy())
    gardien = Agent("G", Actions_G, build_uniform_policy())

    for _ in range(100):
        s = env.reset()
        tireur.resetReturn()
        gardien.resetReturn()
        done = False
        steps = 0

        while not done:
            a_T = tireur.choose_action(s)
            a_G = gardien.choose_action(s)
            s, r_T, r_G, done = env.next_step(s, a_T, a_G)
            tireur.addReward(r_T)
            gardien.addReward(r_G)
            steps += 1

        assert steps <= env.get_horizon(), f"Horizon dépassé : {steps}"
        assert s in Terminal, f"État final non terminal : {s}"


def test_single_agent_projection():
    Transitions = build_transitions(p_acc=0.75)
    env = Environment(All_States, Actions_T, Actions_G, Transitions)
    uniform_pi = build_uniform_policy()

    T_single_T = env.get_single_agent_transitions(uniform_pi, role="T")
    T_single_G = env.get_single_agent_transitions(uniform_pi, role="G")

    for T_dict in (T_single_T, T_single_G):
        for key, outcomes in T_dict.items():
            assert np.isclose(sum(p for _, p in outcomes), 1.0), f"Somme != 1 pour {key}"


if __name__ == "__main__":
    test_transition_probabilities_sum_to_one()
    test_manual_sanity_checks()
    test_random_episodes_and_horizon()
    test_single_agent_projection()
