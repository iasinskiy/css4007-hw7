from collections import defaultdict
import numpy as np


def fixed_policy(obs):
    """Hit below 20; stick at 20 or 21. Action: 0 = stick, 1 = hit."""
    player_sum, dealer_showing, usable_ace = obs
    return 1 if player_sum < 20 else 0


class ModelBasedLearner:
    def __init__(self, gamma=1.0):
        self.gamma = gamma
        # transition_counts[(s, a)][s_next] = count
        self.transition_counts = defaultdict(lambda: defaultdict(int))
        # reward_sums[(s, a)][s_next] = sum of rewards
        self.reward_sums = defaultdict(lambda: defaultdict(float))
        self.sa_counts = defaultdict(int)
        self.states = set()

    def update(self, s, a, r, s_next):
        self.states.add(s)
        if s_next != "END":
            self.states.add(s_next)
        self.sa_counts[(s, a)] += 1
        self.transition_counts[(s, a)][s_next] += 1
        self.reward_sums[(s, a)][s_next] += r

    def get_model_stats(self):
        stats = {}
        for (s, a), total in self.sa_counts.items():
            stats[(s, a)] = {}
            for s_next, cnt in self.transition_counts[(s, a)].items():
                prob = cnt / total
                mean_r = self.reward_sums[(s, a)][s_next] / cnt
                stats[(s, a)][s_next] = {
                    "count": cnt,
                    "total": total,
                    "prob": prob,
                    "mean_reward": mean_r,
                }
        return stats

    def evaluate_policy(self, policy_fn, max_sweeps=10000, tol=1e-6, exact_sweeps=None):
        """
        Synchronous policy evaluation.
        If exact_sweeps is set (e.g. 2 for Part C), runs that exact number of sweeps.
        Returns (V_dict, sweeps_done, converged, unobserved_policy_states, affected_states).
        """
        V = {s: 0.0 for s in self.states}
        sweeps_limit = exact_sweeps if exact_sweeps is not None else max_sweeps
        converged = False
        sweeps_done = 0

        unobserved_policy_states = {
            s for s in self.states if self.sa_counts[(s, policy_fn(s))] == 0
        }

        for sweep in range(1, sweeps_limit + 1):
            V_new = {}
            max_diff = 0.0
            for s in self.states:
                a = policy_fn(s)
                total = self.sa_counts[(s, a)]
                if total == 0:
                    V_new[s] = 0.0
                    continue
                val = 0.0
                for s_next, cnt in self.transition_counts[(s, a)].items():
                    prob = cnt / total
                    mean_r = self.reward_sums[(s, a)][s_next] / cnt
                    v_next = 0.0 if s_next == "END" else V[s_next]
                    val += prob * (mean_r + self.gamma * v_next)
                V_new[s] = val
                max_diff = max(max_diff, abs(V_new[s] - V[s]))

            V = V_new
            sweeps_done = sweep
            if exact_sweeps is None and max_diff < tol:
                converged = True
                break

        # Find states whose value depends on unobserved (s, pi(s)) directly or indirectly
        affected = set(unobserved_policy_states)
        changed = True
        while changed:
            changed = False
            for s in self.states:
                if s in affected:
                    continue
                a = policy_fn(s)
                for s_next in self.transition_counts[(s, a)]:
                    if s_next in affected:
                        affected.add(s)
                        changed = True
                        break

        return V, sweeps_done, converged, unobserved_policy_states, affected


class MonteCarloEvaluator:
    def __init__(self, gamma=1.0):
        self.gamma = gamma
        self.returns_sum = defaultdict(float)
        self.visit_counts = defaultdict(int)

    def update_episode(self, episode):
        """episode: list of (s, a, r, s_next). Every-visit MC."""
        G = 0.0
        episode_returns = []
        for s, a, r, s_next in reversed(episode):
            G = r + self.gamma * G
            episode_returns.append((s, G))
        episode_returns.reverse()
        for s, g_val in episode_returns:
            self.returns_sum[s] += g_val
            self.visit_counts[s] += 1
        return episode_returns

    def get_values(self):
        return {
            s: (self.returns_sum[s] / self.visit_counts[s])
            for s in self.visit_counts
        }


class TD0Evaluator:
    def __init__(self, alpha=0.1, gamma=1.0):
        self.alpha = alpha
        self.gamma = gamma
        self.V = defaultdict(float)
        self.visit_counts = defaultdict(int)

    def update(self, s, r, s_next):
        v_old = self.V[s]
        v_next = 0.0 if s_next == "END" else self.V[s_next]
        target = r + self.gamma * v_next
        v_new = v_old + self.alpha * (target - v_old)
        self.V[s] = v_new
        self.visit_counts[s] += 1
        return {
            "state": s,
            "v_old": v_old,
            "reward": r,
            "v_next": v_next,
            "target": target,
            "v_new": v_new,
        }


class QLearner:
    def __init__(self, alpha=0.1, gamma=1.0, epsilon=0.2, seed=None):
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self.rng = np.random.default_rng(seed)
        # Q[s] = [Q(s, 0), Q(s, 1)]
        self.Q = defaultdict(lambda: np.zeros(2, dtype=np.float64))
        self.sa_counts = defaultdict(lambda: np.zeros(2, dtype=np.int64))

    def select_action(self, s, greedy_only=False):
        if not greedy_only and self.epsilon > 0.0:
            if self.rng.random() < self.epsilon:
                return int(self.rng.integers(0, 2))
        q_vals = self.Q[s]
        if q_vals[0] > q_vals[1]:
            return 0
        elif q_vals[1] > q_vals[0]:
            return 1
        else:
            # Break ties randomly using seeded generator
            return int(self.rng.integers(0, 2))

    def update(self, s, a, r, s_next):
        q_old = float(self.Q[s][a])
        max_q_next = 0.0 if s_next == "END" else float(np.max(self.Q[s_next]))
        target = r + self.gamma * max_q_next
        q_new = q_old + self.alpha * (target - q_old)
        self.Q[s][a] = q_new
        self.sa_counts[s][a] += 1
        return {
            "state": s,
            "action": a,
            "q_old": q_old,
            "reward": r,
            "max_q_next": max_q_next,
            "target": target,
            "q_new": q_new,
        }