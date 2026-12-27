# ==========================================
#  Environment & Agents Initialization
#  Project: MarkovPenaltyKick (MARL)
# ==========================================
import random
import numpy as np
import matplotlib.pyplot as plt


# ==========================================
#  1. Définition de l'Espace d'États & Actions
# ==========================================
Actions_T = ["LEFT", "SHOOT", "RIGHT"]
Actions_G = ["LEFT", "STAY", "RIGHT"]

D_T_VALUES = [-3, -2, -1, 0, 1, 2, 3]
D_G_VALUES = [-2, -1, 0, 1, 2]

Terminal = {"BUT", "RATE"}
S = [(d_T, d_G) for d_T in D_T_VALUES for d_G in D_G_VALUES]  # 35 états non-terminaux
All_States = S + ["BUT", "RATE"]                              # 37 états au total


def p_but_given_distance(z, d_G_next):
    """Probabilité de marquer selon la zone d'arrivée z et la position finale du gardien."""
    if z in (-3, 3):
        return 0.0  # Poteau ou hors-cadre
    delta = abs(z - d_G_next)
    if delta == 0:
        return 0.15
    elif delta == 1:
        return 0.55
    elif delta == 2:
        return 0.85
    else:
        return 0.98


def build_transitions(p_acc=0.75):
    """
    Construit le dictionnaire Transitions au format du cours :
    Transitions[(state, action_T, action_G)] = [(next_state, probability), ...]
    """
    p_dev = (1.0 - p_acc) / 2.0
    delta_T_map = {"LEFT": -1, "SHOOT": 0, "RIGHT": 1}
    delta_G_map = {"LEFT": -1, "STAY": 0, "RIGHT": 1}

    Transitions = {}

    # États non-terminaux
    for s in S:
        d_T, d_G = s
        for a_T in Actions_T:
            for a_G in Actions_G:
                d_G_next = max(-2, min(2, d_G + delta_G_map[a_G]))

                if a_T != "SHOOT":
                    # Phase d'ajustement (déterministe)
                    d_T_next = max(-3, min(3, d_T + delta_T_map[a_T]))
                    Transitions[(s, a_T, a_G)] = [((d_T_next, d_G_next), 1.0)]
                else:
                    # Phase de tir (stochastique avec déviation bornée à ±3)
                    z_center = d_T
                    z_left = max(-3, min(3, d_T - 1))
                    z_right = max(-3, min(3, d_T + 1))

                    p_but = (
                        p_acc * p_but_given_distance(z_center, d_G_next)
                        + p_dev * p_but_given_distance(z_left, d_G_next)
                        + p_dev * p_but_given_distance(z_right, d_G_next)
                    )
                    p_rate = 1.0 - p_but

                    next_list = []
                    if p_but > 0:
                        next_list.append(("BUT", p_but))
                    if p_rate > 0:
                        next_list.append(("RATE", p_rate))
                    Transitions[(s, a_T, a_G)] = next_list

    # États terminaux absorbants
    for s_term in Terminal:
        for a_T in Actions_T:
            for a_G in Actions_G:
                Transitions[(s_term, a_T, a_G)] = [(s_term, 1.0)]

    return Transitions


def build_uniform_policy():
    """Crée une politique initiale uniforme (1/3 pour chaque action) sur tous les états."""
    return {s: [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0] for s in All_States}


# ==========================================
#  2. Classe Environment (Style Lab 1, 2, 3)
# ==========================================
class Environment:
    def __init__(self, states, actions_T, actions_G, transitions, horizon=10):
        self.__states = states
        self.__actions_T = actions_T
        self.__actions_G = actions_G
        self.__transitions = transitions
        self.__horizon = horizon
        self.__step_count = 0

    @staticmethod
    def Reward_T(state_i, action_T, state_j):
        """Récompense du Tireur R_T(s, a_T, s')."""
        if state_i in Terminal:
            return 0
        if state_j == "BUT":
            return 14   # -1 (coût d'étape) + 15
        elif state_j == "RATE":
            return -31  # -1 (coût d'étape) - 30
        else:
            return -1

    @staticmethod
    def Reward_G(state_i, action_G, state_j):
        """Récompense du Gardien R_G(s, a_G, s')."""
        if state_i in Terminal:
            return 0
        if state_j == "BUT":
            return -15
        elif state_j == "RATE":
            return 15
        else:
            return 0

    def reset(self):
        """Réinitialise l'épisode au centre (0, 0) selon rho_0."""
        self.__step_count = 0
        return (0, 0)

    def next_state(self, state_i, action_T, action_G):
        """Tire l'état suivant selon les probabilités de transition."""
        states, probabilities = zip(*self.__transitions[(state_i, action_T, action_G)])
        return random.choices(states, weights=probabilities, k=1)[0]

    def next_step(self, state_i, action_T, action_G):
        """
        Exécute une étape complète (style Lab 3) :
        Retourne (next_state, r_T, r_G, done).
        """
        if state_i in Terminal:
            return state_i, 0, 0, True

        self.__step_count += 1
        state_j = self.next_state(state_i, action_T, action_G)
        done = state_j in Terminal

        # Gestion de l'horizon fini H = 10 : temps écoulé -> RATE
        if not done and self.__step_count >= self.__horizon:
            state_j = "RATE"
            done = True

        r_T = Environment.Reward_T(state_i, action_T, state_j)
        r_G = Environment.Reward_G(state_i, action_G, state_j)
        return state_j, r_T, r_G, done

    def get_transitions(self):
        return self.__transitions

    def get_horizon(self):
        return self.__horizon

    def get_single_agent_transitions(self, fixed_policy, role="T"):
        """
        Projette le Jeu de Markov en dictionnaire Transitions mono-agent pour la DP (Chapitre 2) :
        Transitions_single[(s, a)] = [(s_next, prob), ...]
        """
        Transitions_single = {}
        my_actions = self.__actions_T if role == "T" else self.__actions_G
        adv_actions = self.__actions_G if role == "T" else self.__actions_T

        for s in All_States:
            for a_me in my_actions:
                probs_next = {}
                for idx_adv, a_adv in enumerate(adv_actions):
                    w = fixed_policy[s][idx_adv]
                    if w == 0:
                        continue
                    key = (s, a_me, a_adv) if role == "T" else (s, a_adv, a_me)
                    for s_next, p in self.__transitions[key]:
                        probs_next[s_next] = probs_next.get(s_next, 0.0) + w * p
                Transitions_single[(s, a_me)] = list(probs_next.items())

        return Transitions_single

    def plot_goal(self, state):
        """Visualisation simple de la ligne de but, de la visée (T) et du gardien (G)."""
        plt.figure(figsize=(8, 2.5))
        plt.xlim(-3.5, 3.5)
        plt.ylim(0, 1)
        plt.xticks(D_T_VALUES)
        plt.yticks([])

        # Zones poteaux / hors-cadre en gris clair, cadre en vert clair
        plt.gca().add_patch(plt.Rectangle((-3.5, 0), 1, 1, color="lightgray"))
        plt.gca().add_patch(plt.Rectangle((2.5, 0), 1, 1, color="lightgray"))
        plt.gca().add_patch(plt.Rectangle((-2.5, 0), 5, 1, color="honeydew"))

        if state not in Terminal:
            d_T, d_G = state
            plt.plot(d_T, 0.7, "ro", markersize=14, label="Visée Tireur (d_T)")
            plt.plot(d_G, 0.3, "bs", markersize=14, label="Gardien (d_G)")
            plt.legend(loc="upper right")
            plt.title(f"État courant : Tireur={d_T}, Gardien={d_G}")
        else:
            plt.title(f"État terminal : {state}")

        plt.grid(True, axis="x")
        plt.show()


# ==========================================
#  3. Classe Agent (Style Lab 1, 2, 3)
# ==========================================
class Agent:
    def __init__(self, role, actions, policy):
        self.__role = role            # "T" (Tireur) ou "G" (Gardien)
        self.__actions = actions
        self.__policy = policy
        self.__Return = 0

    def getRole(self):
        return self.__role

    def getReturn(self):
        return self.__Return

    def resetReturn(self):
        self.__Return = 0

    def addReward(self, reward):
        self.__Return += reward

    def set_Policy(self, policy):
        self.__policy = policy

    def get_Policy(self):
        return self.__policy

    def choose_action(self, state):
        """Tire une action selon la politique pi(. | state)."""
        return np.random.choice(self.__actions, p=self.__policy[state])
