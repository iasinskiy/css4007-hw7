
# HW7 submission — Blackjack

## AI-use declaration

I used Gemini (Google) as a coding and formatting assistant to help structure the Python implementations (`src/algorithms.py`, `src/part_c_replay.py`, `src/part_d_sim.py`), resolve a local Windows DLL restriction with `pandas` by switching CSV I/O to Python's built-in `csv` module, and format the Markdown tables in this submission. All mathematical derivations for Part A and Part B were worked out on paper first and verified against the program outputs.

## Setup and reproduction

* **Python version:** Python 3.x (`.venv`)
* **Gymnasium version:** `1.4.0` (`Blackjack-v1`, `natural=False`, `sab=False`)
* **Additional libraries:** `numpy`, `matplotlib` (plus standard library `csv`)

### Installation
```bash
python -m pip install gymnasium numpy matplotlib
```
## Part A — Count states and actions

https://github.com/iasinskiy/css4007-hw7/blob/main/part_a_1.jpg
https://github.com/iasinskiy/css4007-hw7/blob/main/part_a_2.jpg
https://github.com/iasinskiy/css4007-hw7/blob/main/part_a_3.jpg

## Part B — Paper calculations

https://github.com/iasinskiy/css4007-hw7/blob/main/part_b_1.jpg
https://github.com/iasinskiy/css4007-hw7/blob/main/part_b_2.jpg
https://github.com/iasinskiy/css4007-hw7/blob/main/part_b_3.jpg

## Part C — Reproduce the calculations

* **Replay log & full comparison CSV:**
  * [replay-log.txt](https://github.com/iasinskiy/css4007-hw7/blob/main/outputs/paper-replay/replay-log.txt)
  * [comparison.csv](https://github.com/iasinskiy/css4007-hw7/blob/main/outputs/paper-replay/comparison.csv)

| Method | State / action | Sweep / pass / update | Paper result | Program result | Difference | Explanation |
| --- | --- | --- | --- | --- | --- | --- |
| Model-Based | `A` | Sweep 1 | `-0.333333` | `-0.333333` | `0.0` | $\frac{2}{3}(0 + V_0(B)) + \frac{1}{3}(-1 + 0) = -1/3$ |
| Model-Based | `B, C, D, E` | Sweep 1 | `0.0` | `0.0` | `0.0` | Mean terminal rewards at `B, E` are `0`; `C, D` transition with `R=0` to `0`-valued states |
| Model-Based | `A` | Sweep 2 | `-0.333333` | `-0.333333` | `0.0` | $V_1(B) = 0$, so $V_2(A)$ remains $-1/3$ |
| Model-Based | `B, C, D, E` | Sweep 2 | `0.0` | `0.0` | `0.0` | Fixed point reached after Sweep 1 |
| Monte Carlo | `A` | Pass 1 (Final) | `-0.333333` | `-0.333333` | `0.0` | Average of 3 episode returns `(+1, -1, -1) / 3 = -1/3` |
| Monte Carlo | `B` | Pass 1 (Final) | `0.0` | `0.0` | `0.0` | Average of 2 episode returns `(+1, -1) / 2 = 0` |
| Monte Carlo | `C, D, E` | Pass 1 (Final) | `0.0` | `0.0` | `0.0` | Each visited once in Game 3 with return `0` |
| TD(0) | `A` | Pass 1 (G4 S1) | `-0.08` | `-0.08` | `0.0` | After G2 (`-0.1`), G4 S1 bootstraps from $V(B)=0.1$: $-0.1 + 0.1(0.1 - (-0.1)) = -0.08$ |
| TD(0) | `B` | Pass 1 (G4 S2) | `-0.01` | `-0.01` | `0.0` | $0.1 + 0.1(-1 - 0.1) = -0.01$ |
| TD(0) | `A` | Pass 2 (Final) | `-0.14003` | `-0.14003` | `0.0` | Sequential updates across G1 (`-0.073`), G2 (`-0.1657`), G4 (`-0.14003`) |
| TD(0) | `B` | Pass 2 (Final) | `-0.01810` | `-0.01810` | `0.0` | Sequential updates across G1 (`0.091`), G4 (`-0.0181`) |
| TD(0) | `C, D, E` | Pass 2 (Final) | `0.0` | `0.0` | `0.0` | All transitions in Game 3 yield `R=0` with `0` successor values |
| Q-Learning | `A, hit` | Pass 1 (G4 S1) | `-0.08` | `-0.08` | `0.0` | $\max_{a'} Q(B, a') = \max(0, 0.1) = 0.1 \implies -0.08$ |
| Q-Learning | `B, stick` | Pass 1 (G4 S2) | `-0.01` | `-0.01` | `0.0` | Terminal `END` has $\max Q = 0 \implies 0.1 + 0.1(-1 - 0.1) = -0.01$ |
| Q-Learning | `A, hit` | Pass 2 (Final) | `-0.13922` | `-0.13922` | `0.0` | Differs from TD(0) because Pass 2 G1 S1 uses $\max(Q(B,\text{hit})=0, Q(B,\text{stick})=-0.01) = 0$ |
| Q-Learning | `B, stick` | Pass 2 (Final) | `-0.01810` | `-0.01810` | `0.0` | Matches TD(0) at `B` since terminal continuation is `0` |
| Q-Learning | `A, stick` & `B, hit` | Pass 2 (Final) | `0.0` | `0.0` | `0.0` | Untried actions remain at initial `0.0` (making `B, hit` appear greedy despite being risky) |

## Part D — Simulated games

### Fixed-policy value estimates

* **Shared trajectory logs (10,000 games per seed, `0` cut-offs):**
  * [games_seed_11.csv](https://github.com/iasinskiy/css4007-hw7/blob/main/outputs/sim/fixed_policy/games_seed_11.csv)
  * [games_seed_22.csv](https://github.com/iasinskiy/css4007-hw7/blob/main/outputs/sim/fixed_policy/games_seed_22.csv)
  * [games_seed_33.csv](https://github.com/iasinskiy/css4007-hw7/blob/main/outputs/sim/fixed_policy/games_seed_33.csv)
* **Checkpoint value & visit-count tables (`N = 100, 1000, 10000`, split by `usable_ace` and `no_usable_ace`):**
  * Full directory: [outputs/sim/fixed_policy/](https://github.com/iasinskiy/css4007-hw7/tree/main/outputs/sim/fixed_policy) (`mb_seed{S}_n{N}_{ace}.csv`, `mc_seed{S}_n{N}_{ace}.csv`, and `td_seed{S}_n{N}_{ace}.csv`).
* **Missing states & method comparison:**
  * States with zero visits under the fixed policy (common at $N=100$, especially for `usable_ace=True`) are explicitly marked `UNOBS (0)` rather than filled from game rules or displayed as learned zeros. In Model-Based evaluation (`tol=1e-6`, `max_sweeps=10000`, all runs converged), states whose policy action was unobserved or whose transitions reach an unobserved successor policy pair are flagged with `*`.
  * By $N=10,000$, frequently visited states (such as hard `16–19` against dealer `10`) converge closely across Model-Based, Monte Carlo, and TD(0) (around `-0.50` to `-0.75`). Rarely visited states (such as soft `12–13`) show noticeably higher noise in TD(0) than in Monte Carlo or Model-Based evaluation because TD(0) uses a constant step size $\alpha=0.1$ rather than an exact sample average.

### Q-learning and baseline evaluation

* **Summary CSV:** [evaluation_summary.csv](https://github.com/iasinskiy/css4007-hw7/blob/main/outputs/sim/q_learning/evaluation_summary.csv)

| Training seed | Policy / epsilon | Evaluation seed | Wins | Losses | Draws | Cut-offs | Mean reward |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `-` | Fixed Baseline (`hit < 20`) | `1011` | `2962` | `6462` | `576` | `0` | `-0.3500` |
| `11` | Q-Learning ($\epsilon = 0.2$) | `1011` | `4204` | `4894` | `902` | `0` | `-0.0690` |
| `11` | Q-Learning ($\epsilon = 0.0$) | `1011` | `4102` | `4900` | `998` | `0` | `-0.0798` |
| `-` | Fixed Baseline (`hit < 20`) | `1022` | `2935` | `6481` | `584` | `0` | `-0.3546` |
| `22` | Q-Learning ($\epsilon = 0.2$) | `1022` | `4209` | `4847` | `944` | `0` | `-0.0638` |
| `22` | Q-Learning ($\epsilon = 0.0$) | `1022` | `4161` | `4909` | `930` | `0` | `-0.0748` |
| `-` | Fixed Baseline (`hit < 20`) | `1033` | `2950` | `6496` | `554` | `0` | `-0.3546` |
| `33` | Q-Learning ($\epsilon = 0.2$) | `1033` | `4178` | `4941` | `881` | `0` | `-0.0763` |
| `33` | Q-Learning ($\epsilon = 0.0$) | `1033` | `4227` | `4877` | `896` | `0` | `-0.0650` |

*(0 training cut-offs and 0 evaluation cut-offs occurred under the 100-action safety limit across all runs.)*

### Plots and learned policies

* **Training curves (1,000-game block mean rewards):**
  * $\epsilon = 0.2$: [training_curve_eps_0_2.png](https://github.com/iasinskiy/css4007-hw7/blob/main/outputs/sim/q_learning/training_curve_eps_0_2.png) (data: [training_blocks_eps_0_2.csv](https://github.com/iasinskiy/css4007-hw7/blob/main/outputs/sim/q_learning/training_blocks_eps_0_2.csv))
  * $\epsilon = 0.0$: [training_curve_eps_0_0.png](https://github.com/iasinskiy/css4007-hw7/blob/main/outputs/sim/q_learning/training_curve_eps_0_0.png) (data: [training_blocks_eps_0_0.csv](https://github.com/iasinskiy/css4007-hw7/blob/main/outputs/sim/q_learning/training_blocks_eps_0_0.csv))
* **Q-tables with state-action visit counts (`S:q0(c0)|H:q1(c1)`):**
  * **Usable ace (`usable_ace = True`):**
    * $\epsilon = 0.2$: [Seed 11](https://github.com/iasinskiy/css4007-hw7/blob/main/outputs/sim/q_learning/ql_eps_0_2_seed11_q_usable_ace.csv), [Seed 22](https://github.com/iasinskiy/css4007-hw7/blob/main/outputs/sim/q_learning/ql_eps_0_2_seed22_q_usable_ace.csv), [Seed 33](https://github.com/iasinskiy/css4007-hw7/blob/main/outputs/sim/q_learning/ql_eps_0_2_seed33_q_usable_ace.csv)
    * $\epsilon = 0.0$: [Seed 11](https://github.com/iasinskiy/css4007-hw7/blob/main/outputs/sim/q_learning/ql_eps_0_0_seed11_q_usable_ace.csv), [Seed 22](https://github.com/iasinskiy/css4007-hw7/blob/main/outputs/sim/q_learning/ql_eps_0_0_seed22_q_usable_ace.csv), [Seed 33](https://github.com/iasinskiy/css4007-hw7/blob/main/outputs/sim/q_learning/ql_eps_0_0_seed33_q_usable_ace.csv)
  * **No usable ace (`usable_ace = False`):**
    * $\epsilon = 0.2$: [Seed 11](https://github.com/iasinskiy/css4007-hw7/blob/main/outputs/sim/q_learning/ql_eps_0_2_seed11_q_no_usable_ace.csv), [Seed 22](https://github.com/iasinskiy/css4007-hw7/blob/main/outputs/sim/q_learning/ql_eps_0_2_seed22_q_no_usable_ace.csv), [Seed 33](https://github.com/iasinskiy/css4007-hw7/blob/main/outputs/sim/q_learning/ql_eps_0_2_seed33_q_no_usable_ace.csv)
    * $\epsilon = 0.0$: [Seed 11](https://github.com/iasinskiy/css4007-hw7/blob/main/outputs/sim/q_learning/ql_eps_0_0_seed11_q_no_usable_ace.csv), [Seed 22](https://github.com/iasinskiy/css4007-hw7/blob/main/outputs/sim/q_learning/ql_eps_0_0_seed22_q_no_usable_ace.csv), [Seed 33](https://github.com/iasinskiy/css4007-hw7/blob/main/outputs/sim/q_learning/ql_eps_0_0_seed33_q_no_usable_ace.csv)
* **Greedy Hit/Stick policy tables:**
  * **Usable ace (`usable_ace = True`):**
    * $\epsilon = 0.2$: [Seed 11](https://github.com/iasinskiy/css4007-hw7/blob/main/outputs/sim/q_learning/ql_eps_0_2_seed11_policy_usable_ace.csv), [Seed 22](https://github.com/iasinskiy/css4007-hw7/blob/main/outputs/sim/q_learning/ql_eps_0_2_seed22_policy_usable_ace.csv), [Seed 33](https://github.com/iasinskiy/css4007-hw7/blob/main/outputs/sim/q_learning/ql_eps_0_2_seed33_policy_usable_ace.csv)
    * $\epsilon = 0.0$: [Seed 11](https://github.com/iasinskiy/css4007-hw7/blob/main/outputs/sim/q_learning/ql_eps_0_0_seed11_policy_usable_ace.csv), [Seed 22](https://github.com/iasinskiy/css4007-hw7/blob/main/outputs/sim/q_learning/ql_eps_0_0_seed22_policy_usable_ace.csv), [Seed 33](https://github.com/iasinskiy/css4007-hw7/blob/main/outputs/sim/q_learning/ql_eps_0_0_seed33_policy_usable_ace.csv)
  * **No usable ace (`usable_ace = False`):**
    * $\epsilon = 0.2$: [Seed 11](https://github.com/iasinskiy/css4007-hw7/blob/main/outputs/sim/q_learning/ql_eps_0_2_seed11_policy_no_usable_ace.csv), [Seed 22](https://github.com/iasinskiy/css4007-hw7/blob/main/outputs/sim/q_learning/ql_eps_0_2_seed22_policy_no_usable_ace.csv), [Seed 33](https://github.com/iasinskiy/css4007-hw7/blob/main/outputs/sim/q_learning/ql_eps_0_2_seed33_policy_no_usable_ace.csv)
    * $\epsilon = 0.0$: [Seed 11](https://github.com/iasinskiy/css4007-hw7/blob/main/outputs/sim/q_learning/ql_eps_0_0_seed11_policy_no_usable_ace.csv), [Seed 22](https://github.com/iasinskiy/css4007-hw7/blob/main/outputs/sim/q_learning/ql_eps_0_0_seed22_policy_no_usable_ace.csv), [Seed 33](https://github.com/iasinskiy/css4007-hw7/blob/main/outputs/sim/q_learning/ql_eps_0_0_seed33_policy_no_usable_ace.csv)

### Explain your results

1. **Prediction vs. Control:** Model-Based evaluation, Direct Evaluation (Monte Carlo), and TD(0) solve the *prediction* problem—estimating $V^\pi(s)$ for the fixed `hit < 20` rule. Q-learning solves *control*—learning action values $Q(s,a)$ and updating toward $\max_{a'} Q(s',a')$ to discover a better policy.
2. **Terminal Updates (`END`):** Mapping terminal transitions to `END` sets $V(\text{END}) = 0$ and $\max_{a'} Q(\text{END}, a') = 0$. Terminal updates therefore bootstrap strictly from the immediate game outcome (`+1`, `-1`, or `0`) without leaking values between episodes.
3. **Usable Aces:** Without a usable ace, learned policies generally `STICK` on hard `12–16` against weak dealer upcards (`2–6`) so the dealer can bust, and `HIT` up to `17` against strong dealer upcards (`7–A`). With a usable ace, learned policies `HIT` aggressively on soft `13–17` (and soft `18` against strong upcards) because hitting cannot cause an immediate bust.
4. **Exploration ($\epsilon = 0.2$ vs. $\epsilon = 0.0$), Coverage & Seed Variation:** During training, $\epsilon = 0.2$ produces lower block rewards than $\epsilon = 0.0$ because 20% of actions are random exploratory moves (including hitting on 20–21). Once frozen for greedy evaluation, $\epsilon = 0.2$ outperforms $\epsilon = 0.0$ on seeds `1011` (`-0.0690` vs. `-0.0798`) and `1022` (`-0.0638` vs. `-0.0748`) by ensuring both actions are sampled in rarely visited states. With $\epsilon = 0.0$, exploration relies solely on zero-initialization optimism and random tie-breaking, which can prematurely lock in a suboptimal action on low-count states (though on seed `1033` tie-breaking happened to yield `-0.0650`).
5. **Did the Learned Policy Improve?** Yes, across every seed. The fixed `hit < 20` baseline busts frequently on hard `17–19` and averages `-0.3500` to `-0.3546` reward per game (~64.8% losses). All six Q-learning agents cut losses to ~48.5–49.4% and raised mean reward to `-0.0638` through `-0.0798` (+0.27 to +0.29 reward per game), approaching standard basic-strategy performance.
