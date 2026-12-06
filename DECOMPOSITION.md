# DECOMPOSITION — the task in named parts, before any code

## 1. The subproblems

The overarching task is partitioned into five distinct, non-overlapping subproblems:

1. **Shop Environment & Exact Scoring Engine (`ShopEnvScore`)**
   * *Role:* Models the single-product inventory MDP (`ShopParams`, `InventoryEnv`), constructs exact transition probabilities $P$ and expected rewards $R$, and evaluates any policy via exact infinite-horizon discounted return ($\gamma = 0.95$, start stock $s_0 = 5$).
2. **Heuristic Policy Optimization — Order-up-to Sweep (`RouteSweep`)**
   * *Role:* Searches over the restricted class of single-threshold base-stock policies $S \in \{0, \dots, 10\}$ using simulated 100-day episodes and selects the level with the highest sample mean return.
3. **Model-Based Policy Optimization — Value Iteration (`RouteVI`)**
   * *Role:* Computes the exact optimal value function $V^*$ and deterministic greedy policy $\pi^*$ by iteratively applying the Bellman optimality backup over the known transition and reward tables $(P, R)$.
4. **Model-Free Policy Optimization — Tabular Q-Learning (`RouteQL`)**
   * *Role:* Learns an action-value table $Q(s, a)$ strictly from sequential daily experience tuples $(s, a, r, s')$ via $\epsilon$-greedy exploration and decaying-step-size temporal-difference updates, without accessing $(P, R)$.
5. **Controlled Benchmarking, Perturbation & Recommendation (`EvalAndJustify`)**
   * *Role:* Evaluates policies from all three routes under the single exact scoring rule across 10 shared seeds, tests sensitivity to a positive delivery fee ($K > 0$) and varying day budgets, and produces the written recommendation (`JUSTIFICATION.md` and `results.json`).

* **Completeness and Non-Overlap Verification:** Every requirement in the task statement maps one-to-one to a single subproblem: environment dynamics and scoring sit exclusively in `ShopEnvScore`; each of the three optimization methods is isolated in its own route (`RouteSweep`, `RouteVI`, `RouteQL`); and cross-route comparison, condition perturbation, and written justification sit in `EvalAndJustify`. A reader can verify completeness by checking that policy generation, evaluation, sensitivity testing, and reporting each have one dedicated owner, and verify non-overlap by noting that no two subproblems share state mutation or compute the same artifact twice.
* **Why Keep the Three Routes Separate:** Although `RouteSweep`, `RouteVI`, and `RouteQL` share the same input/output signature (mapping a shop to a `TablePolicy`), merging them would obscure their fundamentally different information requirements (simulator vs. full MDP model vs. trajectory samples) and prevent isolated unit testing of each algorithm.

---

## 2. Inputs, outputs and data flow

* **Data Flow Order:**
  1. `ShopParams` is passed into `ShopEnvScore` to produce `(P, R, mask)` and an `InventoryEnv` instance.
  2. `RouteVI` consumes `(P, R, mask, gamma)` $\rightarrow$ outputs `StrategyResult` containing $\pi_{\text{VI}}$.
  3. `RouteSweep` consumes `(InventoryEnv, gamma, n_episodes, seed)` $\rightarrow$ outputs `StrategyResult` containing $\pi_{\text{Sweep}}$.
  4. `RouteQL` consumes `(InventoryEnv, mask, gamma, n_steps, seed, alpha, half_life, epsilon)` $\rightarrow$ outputs `StrategyResult` containing $\pi_{\text{QL}}$.
  5. `ShopEnvScore.score_policy` evaluates $\pi_{\text{VI}}$, $\pi_{\text{Sweep}}$, and $\pi_{\text{QL}}$ to compute exact scores and regret.
  6. `EvalAndJustify` aggregates results across all 10 seeds for $K = 0$ and $K > 0$, exports `results.json`, and informs `JUSTIFICATION.md`.

* **Interface Specifications & Error Handling:**

| Subproblem | Inputs (Name, Type, Shape) | Outputs (Name, Type, Shape) | Failure / Invalid Input Handling |
| :--- | :--- | :--- | :--- |
| **`ShopEnvScore`** | `params: ShopParams`, `policy: TablePolicy`, `gamma: float` | `P: ndarray (11, 11, 11)`, `R: ndarray (11, 11)`, `mask: bool ndarray (11, 11)`, `score: float` | `ShopParams.__post_init__` raises `ValueError` on negative costs, invalid capacity, or probabilities not summing to 1. `TablePolicy` raises `ValueError` if probability weight is placed on an illegal order ($s + a > 10$). |
| **`RouteSweep`** | `params: ShopParams`, `gamma: float`, `n_episodes: int`, `seed: int` | `result: StrategyResult` (`policy: TablePolicy (11, 11)`, `score: float`, `env_steps: int`) | Raises `ValueError` if `n_episodes < 2` (cannot compute standard error). |
| **`RouteVI`** | `p_next: ndarray (11, 11, 11)`, `reward: ndarray (11, 11)`, `mask: bool ndarray (11, 11)`, `v: ndarray (11,)`, `gamma: float`, `tol: float` | `q: ndarray (11, 11)` from backup; `result: StrategyResult` (`policy: TablePolicy (11, 11)`, `backups: int`) | Raises `ValueError` if `gamma >= 1.0`, `q.shape != mask.shape`, or non-finite values appear on legal actions. Raises `RuntimeError` if `max_sweeps` is exceeded without convergence. |
| **`RouteQL`** | `q: ndarray (11, 11)`, `state: int`, `action: int`, `reward: float`, `next_state: int`, `alpha: float`, `gamma: float`, `epsilon: float`, `mask: bool ndarray (11, 11)` | `action: int` (legal order), in-place updated `q[state, action]`, `result: StrategyResult` | Illegal actions are initialized to `-np.inf` and excluded via `mask` during both $\epsilon$-greedy selection and $\max_{a'} Q(s', a')$ bootstrapping. Raises `ValueError` if `alpha_half_life <= 0`. |
| **`EvalAndJustify`** | `vi: StrategyResult`, `sweep: tuple[StrategyResult, ...]`, `q: tuple[StrategyResult, ...]`, `seeds: tuple[int, ...]` | `Comparison` table (`str`), `results.json` (`dict`), `JUSTIFICATION.md` | Raises `ValueError` if fewer than 2 seeds are provided (variance/SD cannot be estimated). |

* **Standalone Implementability:** Each subproblem is specified by strict array shapes, type contracts, and boundary conditions (`mask`), allowing any developer to implement `bellman_backup`, `epsilon_greedy`, or `q_update` independently without inspecting the internal code of the other subproblems.

---

## 3. Constraints, assumptions and the reason for the split

* **Constraints Bearing on Subproblems:**
  * *Information Isolation:* `RouteVI` is permitted full access to `(P, R)`, whereas `RouteSweep` and `RouteQL` are strictly forbidden from reading `(P, R)` and may only interact with `InventoryEnv` via sampled steps.
  * *Common Benchmark Invariants:* All three routes must be evaluated on the exact same `ShopParams`, discount factor ($\gamma = 0.95$), starting stock ($s_0 = 5$), exact infinite-horizon scoring function (`score_policy`), and identical random seed sequence (`SEEDS = 0..9`).
  * *Capacity Constraint:* Every policy must assign zero probability to orders where `stock + order > capacity`.

* **Key Assumptions:**
  1. *Markovian State & Zero Lead Time:* Morning shelf stock $s \in \{0..10\}$ is a complete sufficient statistic for future transitions because orders arrive instantaneously before daily demand occurs (matters for `ShopEnvScore`, `RouteVI`, `RouteQL`).
  2. *Stationary i.i.d. Demand:* Daily customer demand is drawn independently from a fixed known/simulated distribution (matters for all routes).
  3. *Episode Truncation vs. Termination:* Cutting off simulated episodes at 100 days is a calendar truncation, not a terminal state; thus `RouteQL` assumes the shop continues indefinitely and bootstraps future value on day 100.
  4. *Lost Sales:* Unmet demand incurs a goodwill penalty (`shortage_cost`) and is lost rather than backlogged.

* **Reason for the Split & Rejected Alternative:**
  * Separating policy *optimization* (`RouteSweep`, `RouteVI`, `RouteQL`) from policy *evaluation* (`ShopEnvScore.score_policy`) ensures that noisy Monte Carlo rollouts used during training/sweeping do not corrupt the final comparison metric.
  * *Rejected Alternative:* **Coupled Optimization-and-Evaluation (Monte Carlo Scoring for All Routes)** — evaluating each route's final policy using the same noisy 100-day rollout simulator used by `RouteSweep`, rather than isolating an analytical `score_policy` module. I rejected this split because simulation noise in the evaluation metric would mask small differences in regret, make Value Iteration appear stochastic, and conflate policy quality with evaluation variance.

* **Most Critical Assumption:**
  * The **Markovian zero-lead-time assumption** would hurt this approach most if violated. If deliveries took $L \ge 1$ days to arrive, morning shelf stock $s$ alone would cease to be a Markov state (in-transit orders would affect future states). Both `RouteVI` and `RouteQL` would suffer from state aliasing (non-Markovian transitions), causing Bellman backups and Q-learning updates to oscillate or converge to suboptimal policies unless the state space were expanded to track pipeline inventory.
