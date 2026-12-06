# JUSTIFICATION — choosing and defending an ordering route

## 1. Correct application of the candidate strategies

All three candidate strategies were implemented and executed under the exact same Markov Decision Process (`ShopParams`), discount factor ($\gamma = 0.95$), starting inventory ($s_0 = 5$), and infinite-horizon analytical scoring rule (`score_policy`, with `horizon=None`):

* **Value Iteration (`bellman_backup`):** Implemented vectorized one-step lookahead $Q(s, a) = R(s, a) + \gamma \sum_{s'} P(s' \mid s, a) V(s')$ over legal orders (`mask`), iterating until $\max_s |V_{k+1}(s) - V_k(s)| < 10^{-6}$. It passed all three assertions in `check_bellman_backup`. On the base lecture shop ($K = 0$), it converged in **386 sweeps** (**25,476 backups**, `0` environment days) to the exact optimal score of **8,460.2 tenge** (`order up to 4 when stock <= 3`). On the modified shop ($K = 100$), it converged in **25,146 backups** (`0` environment days) to **7,123.3 tenge** (`order up to 5 when stock <= 2`).
* **Tabular Q-Learning (`epsilon_greedy` & `q_update`):** Implemented $\epsilon$-greedy action selection over legal shelf capacities (`mask[state]`) and asynchronous temporal-difference updates $Q(s, a) \leftarrow Q(s, a) + \alpha_n [r + \gamma \max_{a'} Q(s', a') - Q(s, a)]$ with decaying step size $\alpha_n = \frac{0.5}{1 + n/50}$ and $\epsilon = 0.2$. Because 100-day episode boundaries represent calendar *truncation* rather than a terminal state, day-100 transitions properly bootstrap from $\max_{a'} Q(s', a')$. The implementation passed all unit tests in `check_q_learning`.
* **Order-up-to Sweep:** Evaluated all 11 base-stock levels $S \in \{0, \dots, 10\}$ via Monte Carlo rollouts (30 episodes of 100 days = `33,000` environment days per seed) and selected the empirical best level (`picked level 4` across all 10 seeds in both shops).

---

## 2. Grounding in computational principles

The empirical behavior of the three routes follows directly from their underlying mathematical properties:

1. **Exact Contraction vs. Stochastic Approximation:** For $\gamma = 0.95 < 1$, the Bellman optimality operator $\mathcal{T}^*$ is a $\gamma$-contraction in the supremum norm. Because Value Iteration has full access to $(P, R)$, every sweep performs exact expected backups across all states and legal actions, converging deterministically to the unique fixed point $V^*$ with zero variance. By contrast, Q-learning updates single sampled transitions $(s, a, r, s')$. Using a per-pair decaying step size $\alpha_n = 0.5 / (1 + n/50)$ satisfies the Robbins–Monro conditions ($\sum \alpha_n = \infty$, $\sum \alpha_n^2 < \infty$), averaging out demand noise over time—whereas a constant step size would prevent convergence and cause the greedy policy to jitter around the optimum even as experience grows.
2. **Policy-Class Expressiveness ($S$ vs. $(s, S)$ Thresholds):** An order-up-to-$S$ rule restricts the search space to single-threshold policies where any stock $s < S$ triggers an order of $S - s$. In the lecture shop ($K = 0$), purchase cost is strictly linear ($300 \times a$), so a single-threshold policy (`order up to 4 when stock <= 3`) is globally optimal. Introducing a fixed delivery fee $K > 0$ creates a fixed-charge discontinuity at $a = 0$. The optimal policy becomes a two-threshold $(s, S)$ rule (`order up to 5 when stock <= 2` at $K = 100$): the shop waits without ordering when stock is $3$ or $4$, and places a larger batch order up to $5$ once stock drops to $\le 2$ so the fixed fee $K$ is amortized over multiple units. Because the order-up-to sweep can only represent policies where $S = s + 1$, it suffers an irreducible structural approximation error when $K > 0$.

---

## 3. Empirical evidence for the choice

### Base Lecture Shop ($K = 0$, 10 seeds, $\gamma = 0.95$)
* **Value Iteration:** Achieved the exact optimum of **8,460.2 tenge** (`0.0` regret) using **0 environment steps** and **25,476 backups** (`0.02` sec/run).
* **Order-up-to Sweep (33,000 env steps/run):** Matched the exact optimum on every seed, achieving a mean score of **8,460.2 tenge** (SD **0.0**, min **8,460.2**, max **8,460.2**, mean regret **0.0 tenge**, `0.58` sec/run).
* **Q-Learning (100,000 env steps/run):** Achieved a mean score of **8,421.0 tenge** (SD **41.5**, min **8,341.5**, max **8,460.2**), yielding a small mean regret of **39.2 tenge** (`4.35` sec/run) while finding the exact optimal policy on its best seeds (including seed 0 at **8,460.2 tenge**).

### Sensitivity to Delivery Fee $K$ and Choice of $K = 100$ (Parts 4a–4b)
In Part 4a, as $K$ increased across `(0, 50, 100, 200, 300, 400)` tenge, the best possible order-up-to policy (always `level 4`) fell behind Value Iteration's optimum by **0.0**, **54.3**, **352.1**, **983.3**, **1,896.2**, and **2,864.5 tenge** respectively. I chose **$K = 100$ tenge** (half the 200-tenge unit margin, equal to the unit shortage penalty) because it is the smallest tested fee at which single-threshold rules incur a substantial structural penalty (**352.1 tenge**), shifting the optimal policy from `order up to 4 when stock <= 3` to `order up to 5 when stock <= 2`.

At **$K = 100$ tenge** (10 seeds, $\gamma = 0.95$):
* **Value Iteration:** Achieved **7,123.3 tenge** (`0.0` regret, `0` env steps, **25,146 backups**, `0.01` sec/run).
* **Order-up-to Sweep (33,000 env steps/run):** Consistently picked `level 4` on all 10 seeds, scoring **6,771.2 tenge** (SD **0.0**) with a fixed structural regret of **352.1 tenge** (`0.71` sec/run).
* **Q-Learning (100,000 env steps/run):** Learned the two-threshold batching behavior without a model, reaching a mean score of **7,041.5 tenge** (SD **86.7**, min **6,827.3**, max **7,123.3**) and reducing mean regret to **81.8 tenge**—beating the sweep by **270.3 tenge** on average (over three times the cross-seed SD of `86.7`).

### Equal Sample Budget Comparison (Part 4c, $K = 100$ tenge, 10 seeds)
* At **1,000 days**, Q-learning had too few updates to overcome exploration noise (mean regret **844.1 tenge**, SD **339.8**, max **1,330.3**), whereas the sweep (which requires a minimum of 2 episodes $\times$ 11 levels = `2,200` days) achieved **370.9 tenge** mean regret (max **540.3**).
* At **3,000 days and above** (`[3000, 10000, 30000, 100000]`), Q-learning surpassed the sweep on mean regret: **330.4 tenge** (at 3,000 days vs. sweep's **370.9**), **136.0 tenge** (at 10,000 days vs. **370.9**), **81.1 tenge** (at 30,000 days vs. **352.1**), and **81.8 tenge** (at 100,000 days vs. **352.1**). Even Q-learning's worst-seed regret at `30,000` days (**233.2 tenge**) and `100,000` days (**296.0 tenge**) beat the sweep's best possible regret (**352.1 tenge**).

---

## 4. Defence of the selected solution

**Recommended Route by Manager Profile:**
1. **Primary Recommendation — Value Iteration (when demand distributions can be estimated from POS data):** If the shop manager has historical sales records to estimate daily demand probabilities and knows the cost parameters (`price`, `unit_cost`, `holding_cost`, `shortage_cost`, `order_fixed_cost`), **Value Iteration** is unequivocally the best choice. It delivers **0.0 tenge** regret in **0.01–0.02 seconds** using **0 live shop days**, and automatically discovers optimal $(s, S)$ batching policies under any delivery fee.
2. **Secondary Recommendation — Tabular Q-Learning (when only a black-box simulator or large trajectory log $\ge 3,000\text{--}10,000$ days is available without an explicit transition table):** When $K > 0$ ($K = 100$ tenge), **Q-learning** is superior to the order-up-to sweep because it is not restricted to single-threshold rules, cutting mean regret from **352.1 tenge** down to **81.1–81.8 tenge** at 30,000–100,000 simulated days.
3. **Why Operational Constraints Matter ("A day costs a day"):** Neither Q-learning nor the sweep should be trained from scratch on a live physical shop: `10,000` days corresponds to ~27.4 years and `100,000` days to ~274 years, during which $\epsilon = 0.2$ random ordering would cause heavy financial losses. In real operations, a manager should log demand for a few months to fit an empirical distribution and run **Value Iteration** offline.

---

## 5. Limits and sensitivity of the conclusion

* **Conditions That Would Reverse the Choice:**
  * *Zero fixed delivery cost ($K = 0$) or ultra-small simulation budgets ($\le 2,200$ days):* In the base shop ($K = 0$), the optimal policy is a single-threshold rule, so the **Order-up-to Sweep** achieves **0.0 tenge** regret with zero variance in `33,000` days (`0.58` s), outperforming Q-learning (**39.2 tenge** regret, SD **41.5**). Similarly, at a 1,000-day budget under $K = 100$, the sweep's inductive bias outperforms unconverged Q-learning (**370.9** vs. **844.1 tenge** regret).
  * *High-dimensional state/action spaces:* If shelf capacity were thousands of units or lead times were multi-day (requiring pipeline orders in the state), tabular Value Iteration and tabular Q-learning would suffer from the curse of dimensionality, favoring parameterized $(s, S)$ simulation optimization or function approximation.
* **What This Comparison Cannot Settle:**
  * *Model Misspecification Error:* Value Iteration's `0.0` regret assumes `transition_model` knows the exact true demand probabilities. In practice, estimating `demand_probs` from finite historical data introduces estimation error that is not captured in this benchmark.
  * *Non-Stationary Demand & Backlogging:* The environment assumes stationary i.i.d. demand, zero lead time, and lost unmet sales. Seasonal shifts or supply delays would invalidate a static offline policy and require either periodic re-estimation of $(P, R)$ or continual online adaptation.

---

## AI-use declaration

In completing this assignment, I used an AI assistant (Gemini) as a technical reference and writing aid. Specifically, the AI was used to:
1. Clarify the alignment of `DECOMPOSITION.md` and `JUSTIFICATION.md` with the ABET PI 1.1 and PI 1.3 grading dimensions.
2. Verify the array dimension indexing (`p_next[a, s, s2]`) for the vectorized Bellman backup and confirm the distinction between episode truncation and termination in the Q-learning update rule.

All code cells were executed in Google Colab by me, every numerical figure cited in this justification comes directly from my own notebook execution and `results.json`, and I can independently explain the underlying algorithms, convergence properties, and inventory trade-offs presented above.
