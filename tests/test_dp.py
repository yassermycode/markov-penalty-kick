# ==========================================
#  Tests de Validation : Dynamic Programming
# ==========================================
import numpy as np
from env.penalty_env import (
    Environment,
    All_States,
    Actions_T,
    Actions_G,
    build_transitions,
    build_uniform_policy,
)
from algorithms.dp import (
    direct_policy_evaluation,
    iterative_policy_evaluation,
    value_iteration_finite_horizon,
    policy_iteration,
    alternating_best_response,
)


def test_direct_matches_iterative_evaluation():
    Transitions = build_transitions(p_acc=0.75)
    env = Environment(All_States, Actions_T, Actions_G, Transitions, horizon=10)
    pi_unif = build_uniform_policy()

    for role in ("T", "G"):
        T_single = env.get_single_agent_transitions(pi_unif, role=role)
        V_dir = direct_policy_evaluation(T_single, pi_unif, role=role, gamma=0.9)
        V_iter, n_iters = iterative_policy_evaluation(
            T_single, pi_unif, role=role, gamma=0.9, epsilon=1e-6
        )
        max_diff = max(abs(V_dir[s] - V_iter[s]) for s in All_States)
        assert max_diff < 1e-4, f"Écart trop grand ({role}) : {max_diff}"
        assert V_dir["BUT"] == 0.0 and V_dir["RATE"] == 0.0
        assert n_iters > 0


def test_vi_and_pi_against_static_keeper():
    Transitions = build_transitions(p_acc=0.75)
    env = Environment(All_States, Actions_T, Actions_G, Transitions, horizon=10)

    # Gardien figé au centre ("STAY")
    pi_G_stay = {s: [0.0, 1.0, 0.0] for s in All_States}
    T_static = env.get_single_agent_transitions(pi_G_stay, role="T")

    V_vi, pi_vi, _ = value_iteration_finite_horizon(T_static, role="T", h=10, gamma=0.9)
    V_pi, pol_pi, n_rounds = policy_iteration(T_static, role="T", gamma=0.9, epsilon=1e-6)

    # Face à un gardien statique au centre, le tireur se décale en ±2 puis tire (3 coups)
    assert np.isclose(V_vi[0][(0, 0)], -1.2671875, atol=1e-4)
    assert np.isclose(V_pi[(0, 0)], -1.2671875, atol=1e-4)
    assert pi_vi[0][(2, 0)] == "SHOOT" and pi_vi[0][(-2, 0)] == "SHOOT"
    assert Actions_T[int(np.argmax(pol_pi[(2, 0)]))] == "SHOOT"
    assert n_rounds <= 20


def test_alternating_best_response_runs():
    Transitions = build_transitions(p_acc=0.75)
    env = Environment(All_States, Actions_T, Actions_G, Transitions, horizon=10)
    history, pi_T, pi_G = alternating_best_response(env, n_rounds=8, gamma=0.9, epsilon=1e-6)

    assert len(history) == 8
    for s in All_States:
        assert np.isclose(sum(pi_T[s]), 1.0)
        assert np.isclose(sum(pi_G[s]), 1.0)


if __name__ == "__main__":
    test_direct_matches_iterative_evaluation()
    test_vi_and_pi_against_static_keeper()
    test_alternating_best_response_runs()
    print("✅ Tous les tests de Programmation Dynamique sont passés avec succès !")
