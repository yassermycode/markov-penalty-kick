# ==========================================
#  Dynamic Programming (Model-Based)
#  Project: MarkovPenaltyKick (MARL)
# ==========================================
import numpy as np
from env.penalty_env import (
    Environment,
    All_States,
    S,
    Terminal,
    Actions_T,
    Actions_G,
    build_uniform_policy,
)


def get_role_config(role):
    """Retourne la liste des actions et la fonction de récompense associées au rôle."""
    if role == "T":
        return Actions_T, Environment.Reward_T
    elif role == "G":
        return Actions_G, Environment.Reward_G
    else:
        raise ValueError("role doit être 'T' ou 'G'.")


# ==========================================
#  1.1 Direct Policy Evaluation (Système Linéaire)
# ==========================================
def direct_policy_evaluation(transitions_single, policy, role="T", gamma=0.9):
    """
    Résout exactement le système linéaire de Bellman :
    V^pi = r^pi + gamma * P^pi * V^pi  <=>  (I - gamma * P^pi) * V^pi = r^pi
    """
    actions, reward_fn = get_role_config(role)
    n = len(All_States)
    state_idx = {s: i for i, s in enumerate(All_States)}

    # Step 1: Construire la matrice P_pi (37x37) et le vecteur r_pi (37,)
    P_pi = np.zeros((n, n))
    r_pi = np.zeros(n)

    for s in S:  # États non-terminaux uniquement (les terminaux restent fixés à V = 0)
        i = state_idx[s]
        for j, a in enumerate(actions):
            pi_prob = policy[s][j]
            if pi_prob == 0:
                continue
            for s_next, trans_prob in transitions_single[(s, a)]:
                r = reward_fn(s, a, s_next)
                k = state_idx[s_next]
                r_pi[i] += pi_prob * trans_prob * r
                P_pi[i, k] += pi_prob * trans_prob

    # Step 2: Résoudre (I - gamma * P_pi) * V = r_pi
    A_mat = np.eye(n) - gamma * P_pi
    V_vec = np.linalg.solve(A_mat, r_pi)

    # Step 3: Reconvertir le vecteur NumPy en dictionnaire lisible {état: valeur}
    V = {s: float(V_vec[state_idx[s]]) for s in All_States}
    return V


# ==========================================
#  1.2 Iterative Policy Evaluation
# ==========================================
def iterative_policy_evaluation(
    transitions_single, policy, role="T", gamma=0.9, epsilon=1e-6, max_iter=10000
):
    """
    Évalue une politique fixe pi par mises à jour itératives de Bellman jusqu'à Δ < ε.
    Retourne (V, nombre_d_iterations).
    """
    actions, reward_fn = get_role_config(role)

    # Step 1: Initialiser V[s] = 0 pour tous les états
    V = {s: 0.0 for s in All_States}
    k = 0

    # Step 2: Boucler jusqu'à convergence (delta < epsilon)
    while k < max_iter:
        k += 1
        delta = 0.0
        V_new = {s: 0.0 for s in All_States}

        for s in S:
            v = V[s]
            total = 0.0
            for j, a in enumerate(actions):
                Somme = 0.0
                for s_next, prob in transitions_single[(s, a)]:
                    reward = reward_fn(s, a, s_next)
                    Somme += prob * (reward + gamma * V[s_next])
                total += policy[s][j] * Somme
            V_new[s] = total
            delta = max(delta, abs(v - V_new[s]))

        V = V_new
        if delta < epsilon:
            break

    return V, k


# ==========================================
#  2.1 Value Iteration (Backward Recursion, Horizon Fini H)
# ==========================================
def value_iteration_finite_horizon(transitions_single, role="T", h=10, gamma=0.9):
    """
    Récurrence rétrograde de k = h-1 jusqu'à k = 0 (style Lab 2).
    À la dernière étape (k = h-1), toute transition non terminale expire en 'RATE'
    pour rester cohérent avec la règle d'horizon fini de PenaltyKickMARLEnv.next_step().
    Retourne (V_stages, pi_stages, policy_t0_dict).
    """
    actions, reward_fn = get_role_config(role)

    # Step 1: Initialiser les tables V[k][s] et pi[k][s] (cas de base V[h][s] = 0)
    V = [{s: 0.0 for s in All_States} for _ in range(h + 1)]
    pi = [{s: None for s in All_States} for _ in range(h)]

    # Step 2: Récurrence rétrograde (k = h-1, h-2, ..., 0)
    for k in range(h - 1, -1, -1):
        for s in All_States:
            if s in Terminal:
                V[k][s] = 0.0
                pi[k][s] = actions[1]
                continue

            action_max = None
            somme_max = -np.inf

            for a in actions:
                Somme = 0.0
                for s_next, prob in transitions_single[(s, a)]:
                    # Si on atteint l'horizon H sans finir, l'épisode bascule en RATE
                    effective_next = "RATE" if (k == h - 1 and s_next not in Terminal) else s_next
                    reward = reward_fn(s, a, effective_next)
                    Somme += prob * (reward + gamma * V[k + 1][effective_next])

                if Somme > somme_max:
                    somme_max = Somme
                    action_max = a

            V[k][s] = somme_max
            pi[k][s] = action_max

    # Step 3: Convertir pi[0] au format dictionnaire compatible avec la classe Agent
    policy_dict = {}
    for s in All_States:
        probs = [0.0] * len(actions)
        probs[actions.index(pi[0][s])] = 1.0
        policy_dict[s] = probs

    return V, pi, policy_dict


# ==========================================
#  2.2 Policy Iteration (Horizon Infini)
# ==========================================
def policy_iteration(
    transitions_single, initial_policy=None, role="T", gamma=0.9, epsilon=1e-6, max_rounds=100
):
    """
    Alterne Policy Evaluation et Policy Improvement jusqu'à stabilisation de pi.
    Retourne (V*, policy*, nombre_de_tours).
    """
    actions, reward_fn = get_role_config(role)

    # Step 1: Initialiser la politique (copie indépendante pour ne pas modifier l'originale)
    if initial_policy is None:
        policy = build_uniform_policy()
    else:
        policy = {s: list(probs) for s, probs in initial_policy.items()}

    n_rounds = 0

    # Step 2: Boucle Evaluation -> Improvement jusqu'à policy_stable == True
    while n_rounds < max_rounds:
        n_rounds += 1

        # a) Policy Evaluation
        V, _ = iterative_policy_evaluation(
            transitions_single, policy, role=role, gamma=gamma, epsilon=epsilon
        )

        # b) Policy Improvement (glouton / greedy par rapport à V)
        policy_stable = True
        for s in S:
            old_probs = policy[s]
            best_action_idx = 0
            somme_max = -np.inf

            for j, a in enumerate(actions):
                Somme = 0.0
                for s_next, prob in transitions_single[(s, a)]:
                    reward = reward_fn(s, a, s_next)
                    Somme += prob * (reward + gamma * V[s_next])

                # Marge 1e-12 pour éviter les oscillations dues aux erreurs flottantes
                if Somme > somme_max + 1e-12:
                    somme_max = Somme
                    best_action_idx = j

            new_probs = [0.0] * len(actions)
            new_probs[best_action_idx] = 1.0

            if new_probs != old_probs:
                policy_stable = False
            policy[s] = new_probs

        # c) Condition d'arrêt
        if policy_stable:
            break

    return V, policy, n_rounds


# ==========================================
#  3. Alternating Best-Response (Pont Multi-Agent)
# ==========================================
def alternating_best_response(env, n_rounds=8, gamma=0.9, epsilon=1e-6):
    """
    Fige tour à tour le Gardien puis le Tireur pour calculer la meilleure réponse (DP).
    Permet d'observer les cycles d'oscillation en politiques déterministes.
    Retourne (history, last_pi_T, last_pi_G).
    """
    # Gardien initialement statique au centre ("STAY")
    pi_G = {s: [0.0, 1.0, 0.0] for s in All_States}
    pi_T = build_uniform_policy()
    history = []

    for r in range(1, n_rounds + 1):
        # 1. Meilleure réponse du Tireur face au Gardien figé
        T_single_T = env.get_single_agent_transitions(pi_G, role="T")
        V_T, pi_T, _ = policy_iteration(T_single_T, role="T", gamma=gamma, epsilon=epsilon)

        # 2. Meilleure réponse du Gardien face au Tireur figé
        T_single_G = env.get_single_agent_transitions(pi_T, role="G")
        V_G, pi_G, _ = policy_iteration(T_single_G, role="G", gamma=gamma, epsilon=epsilon)

        history.append({
            "round": r,
            "V_T_00": V_T[(0, 0)],
            "V_G_00": V_G[(0, 0)],
            "a_T_00": Actions_T[int(np.argmax(pi_T[(0, 0)]))],
            "a_G_00": Actions_G[int(np.argmax(pi_G[(0, 0)]))],
            "a_T_20": Actions_T[int(np.argmax(pi_T[(2, 0)]))],
            "a_T_m20": Actions_T[int(np.argmax(pi_T[(-2, 0)]))],
        })

    return history, pi_T, pi_G
