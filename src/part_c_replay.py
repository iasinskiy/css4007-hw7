import csv
import os
from algorithms import (
    ModelBasedLearner,
    MonteCarloEvaluator,
    TD0Evaluator,
    QLearner,
)

PAPER_RESULTS = {
    ("Model-Based", "A", "Sweep 1"): -1.0 / 3.0,
    ("Model-Based", "B", "Sweep 1"): 0.0,
    ("Model-Based", "C", "Sweep 1"): 0.0,
    ("Model-Based", "D", "Sweep 1"): 0.0,
    ("Model-Based", "E", "Sweep 1"): 0.0,
    ("Model-Based", "A", "Sweep 2"): -1.0 / 3.0,
    ("Model-Based", "B", "Sweep 2"): 0.0,
    ("Model-Based", "C", "Sweep 2"): 0.0,
    ("Model-Based", "D", "Sweep 2"): 0.0,
    ("Model-Based", "E", "Sweep 2"): 0.0,
    ("Monte Carlo", "A", "Final"): -1.0 / 3.0,
    ("Monte Carlo", "B", "Final"): 0.0,
    ("Monte Carlo", "C", "Final"): 0.0,
    ("Monte Carlo", "D", "Final"): 0.0,
    ("Monte Carlo", "E", "Final"): 0.0,
    ("TD(0)", "A", "Pass 1"): -0.08,
    ("TD(0)", "B", "Pass 1"): -0.01,
    ("TD(0)", "A", "Pass 2"): -0.14003,
    ("TD(0)", "B", "Pass 2"): -0.01810,
    ("TD(0)", "C", "Pass 2"): 0.0,
    ("TD(0)", "D", "Pass 2"): 0.0,
    ("TD(0)", "E", "Pass 2"): 0.0,
    ("Q-Learning", "A,hit", "Pass 1"): -0.08,
    ("Q-Learning", "B,stick", "Pass 1"): -0.01,
    ("Q-Learning", "A,hit", "Pass 2"): -0.13922,
    ("Q-Learning", "B,stick", "Pass 2"): -0.01810,
    ("Q-Learning", "A,stick", "Pass 2"): 0.0,
    ("Q-Learning", "B,hit", "Pass 2"): 0.0,
}


def main():
    os.makedirs("outputs/paper-replay", exist_ok=True)

    state_sums = {}
    all_labels = []
    with open("data/states.csv", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            lbl = row["label"].strip()
            all_labels.append(lbl)
            state_sums[lbl] = int(row["player_sum"])

    def paper_fixed_policy(s):
        return 1 if state_sums[s] < 20 else 0

    transitions = []
    with open("data/paper-games.csv", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            g = int(row["game"])
            step = int(row["step"])
            s = row["state"].strip()
            a = int(row["action"])
            a_str = "hit" if a == 1 else "stick"
            s_next = row["next_state"].strip()
            r = float(row["reward"])
            transitions.append((g, step, s, a, a_str, s_next, r))

    log_lines = []
    def log(msg=""):
        print(msg)
        log_lines.append(msg)

    # 1. Model-Based Learning
    log("=== 1. MODEL-BASED LEARNING ===")
    mb = ModelBasedLearner(gamma=1.0)
    for g, step, s, a, a_str, s_next, r in transitions:
        mb.update(s, a, r, s_next)
    for s in all_labels:
        mb.states.add(s)

    stats = mb.get_model_stats()
    for (s, a), next_dict in sorted(stats.items()):
        a_name = "hit" if a == 1 else "stick"
        for s_next, info in next_dict.items():
            log(f"  ({s}, {a_name}) -> {s_next}: count={info['count']}/{info['total']}, "
                f"P={info['prob']:.6f}, mean_R={info['mean_reward']:.6f}")

    V1, _, _, _, _ = mb.evaluate_policy(paper_fixed_policy, exact_sweeps=1)
    V2, _, _, _, _ = mb.evaluate_policy(paper_fixed_policy, exact_sweeps=2)
    for s in all_labels:
        log(f"  State {s}: V1={V1[s]:.6f}, V2={V2[s]:.6f}")

    # 2. Direct Evaluation (Every-Visit Monte Carlo)
    log("\n=== 2. DIRECT EVALUATION (MONTE CARLO) ===")
    mc = MonteCarloEvaluator(gamma=1.0)
    games_grouped = {}
    for item in transitions:
        games_grouped.setdefault(item[0], []).append((item[2], item[3], item[6], item[5]))

    for g_id in sorted(games_grouped.keys()):
        ep_rets = mc.update_episode(games_grouped[g_id])
        log(f"  Game {g_id} returns: {ep_rets}")

    mc_vals = mc.get_values()
    for s in all_labels:
        cnt = mc.visit_counts[s]
        val = mc_vals.get(s, 0.0)
        log(f"  State {s}: count={cnt}, sum={mc.returns_sum[s]:.6f}, V={val:.6f}")

    # 3. TD(0) — Two passes
    log("\n=== 3. TD(0) (TWO PASSES) ===")
    td = TD0Evaluator(alpha=0.1, gamma=1.0)
    td_pass1 = {}
    for p in (1, 2):
        log(f"  --- Pass {p} ---")
        for g, step, s, a, a_str, s_next, r in transitions:
            upd = td.update(s, r, s_next)
            log(f"  G{g} S{step} ({s}->{s_next}): V_old={upd['v_old']:.6f}, R={r}, "
                f"V_next={upd['v_next']:.6f}, target={upd['target']:.6f}, V_new={upd['v_new']:.6f}")
        if p == 1:
            td_pass1 = {s: td.V[s] for s in all_labels}

    # 4. Q-Learning — Two passes
    log("\n=== 4. Q-LEARNING (TWO PASSES) ===")
    ql = QLearner(alpha=0.1, gamma=1.0, epsilon=0.0, seed=42)
    ql_pass1 = {}
    for p in (1, 2):
        log(f"  --- Pass {p} ---")
        for g, step, s, a, a_str, s_next, r in transitions:
            upd = ql.update(s, a, r, s_next)
            log(f"  G{g} S{step} ({s},{a_str}->{s_next}): Q_old={upd['q_old']:.6f}, R={r}, "
                f"maxQ_next={upd['max_q_next']:.6f}, target={upd['target']:.6f}, Q_new={upd['q_new']:.6f}")
        if p == 1:
            ql_pass1 = {
                "A,hit": float(ql.Q["A"][1]),
                "B,stick": float(ql.Q["B"][0]),
            }

    log("\n  Final Q-table:")
    for s in all_labels:
        q0, q1 = ql.Q[s][0], ql.Q[s][1]
        greedy = "stick" if q0 > q1 else ("hit" if q1 > q0 else "tie")
        log(f"  State {s}: Q(stick)={q0:.6f}, Q(hit)={q1:.6f} -> greedy={greedy}")

    prog_lookup = {
        ("Model-Based", "A", "Sweep 1"): V1["A"],
        ("Model-Based", "B", "Sweep 1"): V1["B"],
        ("Model-Based", "C", "Sweep 1"): V1["C"],
        ("Model-Based", "D", "Sweep 1"): V1["D"],
        ("Model-Based", "E", "Sweep 1"): V1["E"],
        ("Model-Based", "A", "Sweep 2"): V2["A"],
        ("Model-Based", "B", "Sweep 2"): V2["B"],
        ("Model-Based", "C", "Sweep 2"): V2["C"],
        ("Model-Based", "D", "Sweep 2"): V2["D"],
        ("Model-Based", "E", "Sweep 2"): V2["E"],
        ("Monte Carlo", "A", "Final"): mc_vals.get("A", 0.0),
        ("Monte Carlo", "B", "Final"): mc_vals.get("B", 0.0),
        ("Monte Carlo", "C", "Final"): mc_vals.get("C", 0.0),
        ("Monte Carlo", "D", "Final"): mc_vals.get("D", 0.0),
        ("Monte Carlo", "E", "Final"): mc_vals.get("E", 0.0),
        ("TD(0)", "A", "Pass 1"): td_pass1["A"],
        ("TD(0)", "B", "Pass 1"): td_pass1["B"],
        ("TD(0)", "A", "Pass 2"): td.V["A"],
        ("TD(0)", "B", "Pass 2"): td.V["B"],
        ("TD(0)", "C", "Pass 2"): td.V["C"],
        ("TD(0)", "D", "Pass 2"): td.V["D"],
        ("TD(0)", "E", "Pass 2"): td.V["E"],
        ("Q-Learning", "A,hit", "Pass 1"): ql_pass1["A,hit"],
        ("Q-Learning", "B,stick", "Pass 1"): ql_pass1["B,stick"],
        ("Q-Learning", "A,hit", "Pass 2"): float(ql.Q["A"][1]),
        ("Q-Learning", "B,stick", "Pass 2"): float(ql.Q["B"][0]),
        ("Q-Learning", "A,stick", "Pass 2"): float(ql.Q["A"][0]),
        ("Q-Learning", "B,hit", "Pass 2"): float(ql.Q["B"][1]),
    }

    fieldnames = [
        "Method",
        "State / State-Action",
        "Sweep / Pass",
        "Paper Result",
        "Program Result",
        "Difference",
    ]
    with open("outputs/paper-replay/comparison.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for (method, target, stage), paper_val in PAPER_RESULTS.items():
            prog_val = prog_lookup[(method, target, stage)]
            writer.writerow({
                "Method": method,
                "State / State-Action": target,
                "Sweep / Pass": stage,
                "Paper Result": round(paper_val, 6),
                "Program Result": round(prog_val, 6),
                "Difference": round(prog_val - paper_val, 8),
            })
    with open("outputs/paper-replay/replay-log.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(log_lines))
    print("\nSaved outputs/paper-replay/comparison.csv and replay-log.txt")


if __name__ == "__main__":
    main()
