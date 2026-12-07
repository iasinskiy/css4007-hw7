import csv
import os
import gymnasium as gym
import numpy as np

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    HAS_MPL = True
except Exception as e:
    print(f"Warning: matplotlib unavailable ({e}), will save plot data to CSV.")
    HAS_MPL = False

from algorithms import (
    fixed_policy,
    ModelBasedLearner,
    MonteCarloEvaluator,
    TD0Evaluator,
    QLearner,
)

MAX_ACTIONS_LIMIT = 100


def write_csv(path, rows, fieldnames=None):
    if not rows:
        return
    if fieldnames is None:
        fieldnames = list(rows[0].keys())
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def normalize_obs(obs):
    return (int(obs[0]), int(obs[1]), bool(obs[2]))


def collect_fixed_policy_games(seed, num_games=10000):
    env = gym.make("Blackjack-v1", natural=False, sab=False)
    logs = []
    episodes = []
    cutoffs = 0

    for game_idx in range(1, num_games + 1):
        obs, _ = env.reset(seed=seed if game_idx == 1 else None)
        obs = normalize_obs(obs)
        ep = []
        step = 0
        cutoff_hit = False

        while True:
            if step >= MAX_ACTIONS_LIMIT:
                cutoffs += 1
                cutoff_hit = True
                break
            step += 1
            action = fixed_policy(obs)
            next_obs_raw, reward, terminated, truncated, _ = env.step(action)
            done = bool(terminated or truncated)
            next_obs_logged = normalize_obs(next_obs_raw)
            learner_next = "END" if done else next_obs_logged

            logs.append({
                "seed": seed,
                "game": game_idx,
                "step": step,
                "obs": str(obs),
                "action": action,
                "reward": float(reward),
                "next_obs": str(next_obs_logged),
                "terminal": done,
            })
            ep.append((obs, action, float(reward), learner_next))
            obs = next_obs_logged
            if done:
                break

        if not cutoff_hit:
            episodes.append(ep)

    env.close()
    return logs, episodes, cutoffs


def build_value_grid(V_dict, counts_dict, usable_ace, affected_set=None):
    rows = []
    for p_sum in range(12, 22):
        row = {"player_sum": p_sum}
        for d_card in range(1, 11):
            s = (p_sum, d_card, usable_ace)
            cnt = counts_dict.get(s, 0)
            if cnt == 0 or s not in V_dict:
                row[f"D{d_card}"] = "UNOBS (0)"
            else:
                tag = "*" if (affected_set and s in affected_set) else ""
                row[f"D{d_card}"] = f"{V_dict[s]:.3f}{tag} ({cnt})"
        rows.append(row)
    return rows


def run_fixed_policy_evaluation(out_dir):
    os.makedirs(out_dir, exist_ok=True)
    seeds = [11, 22, 33]
    checkpoints = [100, 1000, 10000]

    for seed in seeds:
        print(f"[Part D - Fixed Policy] Collecting 10,000 games for seed {seed}...")
        logs, episodes, cutoffs = collect_fixed_policy_games(seed, num_games=10000)
        write_csv(f"{out_dir}/games_seed_{seed}.csv", logs)
        print(f"  Seed {seed}: completed={len(episodes)}, cutoffs={cutoffs}")

        mb = ModelBasedLearner(gamma=1.0)
        mc = MonteCarloEvaluator(gamma=1.0)
        td = TD0Evaluator(alpha=0.1, gamma=1.0)

        for idx, ep in enumerate(episodes, start=1):
            for s, a, r, s_next in ep:
                mb.update(s, a, r, s_next)
                td.update(s, r, s_next)
            mc.update_episode(ep)

            if idx in checkpoints:
                V_mb, sweeps, conv, unobs, affected = mb.evaluate_policy(
                    fixed_policy, max_sweeps=10000, tol=1e-6
                )
                if not conv:
                    print(f"  WARNING: Model-Based did not converge at {idx} games (seed {seed})")

                V_mc = mc.get_values()
                V_td = dict(td.V)

                for ua in [True, False]:
                    ua_str = "usable_ace" if ua else "no_usable_ace"
                    write_csv(
                        f"{out_dir}/mb_seed{seed}_n{idx}_{ua_str}.csv",
                        build_value_grid(V_mb, mc.visit_counts, ua, affected),
                    )
                    write_csv(
                        f"{out_dir}/mc_seed{seed}_n{idx}_{ua_str}.csv",
                        build_value_grid(V_mc, mc.visit_counts, ua),
                    )
                    write_csv(
                        f"{out_dir}/td_seed{seed}_n{idx}_{ua_str}.csv",
                        build_value_grid(V_td, td.visit_counts, ua),
                    )


def train_q_learning(seed, epsilon, num_games=50000):
    env = gym.make("Blackjack-v1", natural=False, sab=False)
    agent = QLearner(alpha=0.1, gamma=1.0, epsilon=epsilon, seed=seed)
    rewards_history = []
    cutoffs = 0

    for game_idx in range(1, num_games + 1):
        obs, _ = env.reset(seed=seed if game_idx == 1 else None)
        obs = normalize_obs(obs)
        ep_reward = 0.0
        step = 0
        cutoff_hit = False

        while True:
            if step >= MAX_ACTIONS_LIMIT:
                cutoffs += 1
                cutoff_hit = True
                break
            step += 1
            action = agent.select_action(obs, greedy_only=False)
            next_obs_raw, reward, terminated, truncated, _ = env.step(action)
            done = bool(terminated or truncated)
            next_obs = normalize_obs(next_obs_raw)
            learner_next = "END" if done else next_obs

            agent.update(obs, action, float(reward), learner_next)
            ep_reward += float(reward)
            obs = next_obs
            if done:
                break

        if not cutoff_hit:
            rewards_history.append(ep_reward)

    env.close()
    return agent, rewards_history, cutoffs


def evaluate_policy_games(eval_seed, policy_fn, num_games=10000):
    env = gym.make("Blackjack-v1", natural=False, sab=False)
    wins, losses, draws, cutoffs = 0, 0, 0, 0
    total_reward = 0.0

    for game_idx in range(1, num_games + 1):
        obs, _ = env.reset(seed=eval_seed if game_idx == 1 else None)
        obs = normalize_obs(obs)
        step = 0
        cutoff_hit = False

        while True:
            if step >= MAX_ACTIONS_LIMIT:
                cutoffs += 1
                cutoff_hit = True
                break
            step += 1
            action = policy_fn(obs)
            next_obs_raw, reward, terminated, truncated, _ = env.step(action)
            done = bool(terminated or truncated)
            obs = normalize_obs(next_obs_raw)
            if done:
                r = float(reward)
                total_reward += r
                if r > 0:
                    wins += 1
                elif r < 0:
                    losses += 1
                else:
                    draws += 1
                break

    env.close()
    valid_games = num_games - cutoffs
    mean_r = total_reward / valid_games if valid_games > 0 else 0.0
    return {
        "wins": wins,
        "losses": losses,
        "draws": draws,
        "cutoffs": cutoffs,
        "mean_reward": round(mean_r, 6),
    }


def save_q_tables(agent, prefix):
    for ua in [True, False]:
        ua_str = "usable_ace" if ua else "no_usable_ace"
        q_rows, pol_rows = [], []
        for p_sum in range(12, 22):
            q_row = {"player_sum": p_sum}
            p_row = {"player_sum": p_sum}
            for d_card in range(1, 11):
                s = (p_sum, d_card, ua)
                q0, q1 = agent.Q[s][0], agent.Q[s][1]
                c0, c1 = agent.sa_counts[s][0], agent.sa_counts[s][1]
                q_row[f"D{d_card}"] = f"S:{q0:.2f}({c0})|H:{q1:.2f}({c1})"
                if c0 == 0 and c1 == 0:
                    p_row[f"D{d_card}"] = "UNVISITED"
                elif q0 > q1:
                    p_row[f"D{d_card}"] = "STICK"
                elif q1 > q0:
                    p_row[f"D{d_card}"] = "HIT"
                else:
                    p_row[f"D{d_card}"] = "TIE"
            q_rows.append(q_row)
            pol_rows.append(p_row)
        write_csv(f"{prefix}_q_{ua_str}.csv", q_rows)
        write_csv(f"{prefix}_policy_{ua_str}.csv", pol_rows)


def run_q_learning_experiments(out_dir):
    os.makedirs(out_dir, exist_ok=True)
    seed_pairs = [(11, 1011), (22, 1022), (33, 1033)]
    eval_summary = []

    for eps in [0.2, 0.0]:
        eps_tag = f"eps_{str(eps).replace('.', '_')}"
        curve_rows = []
        if HAS_MPL:
            plt.figure(figsize=(10, 5))

        for train_seed, eval_seed in seed_pairs:
            print(f"[Part D - Q-Learning] Training eps={eps}, seed={train_seed}...")
            agent, rewards_hist, train_cutoffs = train_q_learning(
                seed=train_seed, epsilon=eps, num_games=50000
            )
            save_q_tables(agent, f"{out_dir}/ql_{eps_tag}_seed{train_seed}")

            arr = np.array(rewards_hist)
            num_blocks = len(arr) // 1000
            block_means = arr[: num_blocks * 1000].reshape(num_blocks, 1000).mean(axis=1)
            blocks_x = np.arange(1, num_blocks + 1) * 1000

            for bx, bm in zip(blocks_x, block_means):
                curve_rows.append({"seed": train_seed, "games": int(bx), "mean_reward": round(float(bm), 6)})

            if HAS_MPL:
                plt.plot(blocks_x, block_means, label=f"Seed {train_seed}")

            agent.rng = np.random.default_rng(eval_seed)
            q_eval = evaluate_policy_games(
                eval_seed, lambda s: agent.select_action(s, greedy_only=True), 10000
            )
            eval_summary.append({
                "Policy": f"Q-Learning (eps={eps})",
                "Train Seed": train_seed,
                "Eval Seed": eval_seed,
                "Train Cutoffs": train_cutoffs,
                **q_eval,
            })

            if eps == 0.2:
                base_eval = evaluate_policy_games(eval_seed, fixed_policy, 10000)
                eval_summary.append({
                    "Policy": "Fixed Baseline (hit < 20)",
                    "Train Seed": "-",
                    "Eval Seed": eval_seed,
                    "Train Cutoffs": 0,
                    **base_eval,
                })

        write_csv(f"{out_dir}/training_blocks_{eps_tag}.csv", curve_rows)
        if HAS_MPL:
            plt.title(f"Q-Learning Training Mean Reward per 1,000-Game Block (epsilon={eps})")
            plt.xlabel("Training Games")
            plt.ylabel("Mean Reward (1,000-game block)")
            plt.legend()
            plt.grid(True, alpha=0.3)
            plt.tight_layout()
            plt.savefig(f"{out_dir}/training_curve_{eps_tag}.png", dpi=150)
            plt.close()

    write_csv(f"{out_dir}/evaluation_summary.csv", eval_summary)
    print("\n=== EVALUATION SUMMARY ===")
    for row in eval_summary:
        print(row)


if __name__ == "__main__":
    run_fixed_policy_evaluation("outputs/sim/fixed_policy")
    run_q_learning_experiments("outputs/sim/q_learning")
