- **Submission Header:** Problem 3 – Adversarial Market-Making Agent (Bonus Track: Yubi Market-Making Challenge)
- **Candidate Name:** Om Mishra
- **Institution & Roll Identifier:** Vellore Institute of Technology, Chennai | 23BAI1209
- **GitHub Repository Link:** https://github.com/OmMishra0717/Yubi-challenge-3-Market-Making-Tournament.git
- **Target Commit Hash:** 275ff8577c2821e3f9242a424666e41a60421de8

## 1. Problem Definition
Market makers earn bid-ask spread on uninformed flow while facing **adverse selection** (snipers hitting stale quotes after jumps), **toxic directional sweeps**, and **order-book spoofing**. Naive quoters accumulate toxic inventory and bleed PnL across regime shifts. We engineer an adaptive market maker that stays profitable in balanced flow while bounding inventory, latency, and adverse-selection losses under adversarial attacks, historical replay, and live tournaments.

## 2. Solution Approach with Use Case
1. **Scenario / Replay Selection:** Choose stochastic stress regimes, 6-round championship, historical L2 CSV replay, or remote WebSocket tournament (`src/cli.py`).
2. **Observation:** Agents receive only immutable L2 `BookSnapshot` and private `AgentSnapshot` (no latent $S_t$).
3. **Adaptive Quoting:** Our **Adversarial Adaptive Market Maker (AAMM)** filters spoofed depth, updates Kalman fair value, scores directional toxicity, layers calm multi-tier `POST_ONLY` quotes, and triggers emergency `IOC` unwinds via `RiskGuard`.
4. **Settlement & Leaderboard:** The CLOB preserves FIFO queue priority on unchanged quotes, audits exact conservation invariants, and ranks agents live.

**Decision Trade-Off:** We chose an online interpretable statistical/control architecture (Kalman + VPIN + Avellaneda-Stoikov) over deep RL because it requires zero offline training, generalizes immediately to unseen jump regimes, and executes in sub-millisecond Python latency.

## 3. User Interface Design
A zero-CDN **Starlette + WebSocket Terminal** (`src/ui/`) streams frames to an HTML5 Canvas dashboard: single-round live playback, 6-round Championship, dynamic bot registration (`/api/agents/register`), JSON export, price/Kalman charts, PnL race, L2 ladder, and toxicity gauges.

## 4. System Architecture & Technical Approach
- **Deterministic CLOB (`src/exchange/`):** `SortedDict` levels ($O(\log P)$ insert, $O(1)$ BBO), `deque` FIFO queues, $O(1)$ cancel, and diff-based quoting preserving queue priority. Integer ticks (`$0.01`) and micro-dollars (`1e-6` USD) prevent float drift.
- **Fair Value & Spoof Filter (`src/agent/`):** Rolling `cancel/add` ratios and top-3 depth spikes score `spoof_bid`/`spoof_ask` $\in [0,1]$, attenuating fake depth in Stoikov microprice. An innovation-triggered 1D Kalman filter boosts process noise $Q$ when $|z|>2.6$, snapping across jumps while smoothing noise; volatility blends EWMA and bipower variation.
- **Toxicity & Asymmetric Quoting:** Volume-bucketed VPIN (deadzone `0.24`), clean OFI, and multi-horizon markout ($h \in \{2,6,15\}$) produce directional `buy_tox`/`sell_tox`. Reservation price follows Avellaneda-Stoikov ($r_t = \hat{S}_t - q_t\gamma_t\hat{\sigma}_t^2\tau + \beta\text{OFI}_t$); half-spreads widen by `(1 + 1.15 * side_tox)`, pulling exposed quotes when toxicity exceeds `0.95`.

## 5. Invariants, Concurrency & Edge Conditions
- **Exact Conservation:** Every step verifies $\sum_a q_a = 0$ and $\sum_a \text{cash}_a + \text{fee\_pool} = \sum_a \text{cash}_{a,0}$ in integer micro-dollars.
- **Zero Double-Fill & STP:** Monotonic `exec_id` uniqueness is audited; crossing own resting order cancels the resting order.
- **Risk Boundaries (`RiskGuard`):** Guarantees positive prices, `bid < ask`, `POST_ONLY` passivity, $|q| \le 35$, and a `$550` drawdown circuit breaker (`CIRCUIT_BREAKER_UNWIND` + bounded `IOC` unwind).
- **Edge Cases Tested:** Thin books, partial fills, `POST_ONLY` rejections, queue preservation, spoof bursts, flash shocks, CSV replay, and remote WebSocket protocol.

## 6. Empirical Benchmarks & Performance Metrics
**Setup:** `$100,000` cash, `-0.5 bps` maker rebate, `+2.0 bps` taker fee, `6` agents, `10` rounds (`6` core + `4` random OOS).

| Scenario | AAMM (Ours) | Vanilla AS | Naive Sym | Undercutter |
| :--- | :---: | :---: | :---: | :---: |
| **Calm Balanced** | **+\$21.86** (Sharpe 4.57) | +\$15.31 | +\$1.41 | +\$16.30 |
| **Sniper Storm** | **-\$18.12** (DD \$22.14) | -\$117+ | -\$179+ | -\$300+ |
| **Flash Crash** | **-\$5.66** (DD \$16.86) | -\$62.87 | -\$129.49 | -\$161.53 |
| **Live Final** | **-\$3.51** (DD \$6.26) | -\$126+ | -\$328+ | -\$425+ |
| **10-Round Total** | **-\$172.21 (9/10 wins)** | -\$648.01 | -\$1,121.35 | -\$1,795.05 |

AAMM achieved `100%` maker ratio, `p99 = 392.6–510.5 μs` quoting latency, cutting losses **73.4% vs. Vanilla AS** and **90.4% vs. Undercutter**. All 24 automated tests pass.

## 7. Trade-Off Analysis & Scalability Limits
- **Trade-offs:** Integer ticks (`$0.01`) trade sub-cent granularity for exact conservation; `SortedDict + deque` trades minor memory overhead for $O(1)$ BBO/cancel.
- **10× Scale Bottlenecks & Remediation:** At 10× throughput, Python object allocation and snapshot copying dominate. Remediation: port `OrderBook` and estimators to Rust/Cython with lock-free ring-buffered L2 deltas.

## 8. AI Assistance Audit Log (Mandatory)
- **Tools:** Antigravity (Gemini) for scaffolding, quantitative prototyping, and test generation.
- **Flaw Diagnosed & Fixed:** Initial quoting applied raw VPIN (`1.30 * vpin_buy`) without a noise deadzone, widening spreads prematurely during normal Poisson variance; adding a deadzone (`(VPIN - 0.24)/0.76`) fixed calm queue capture. Similarly, adding ungated multi-tier quotes exposed outer levels to jump snipers; gating extra tiers strictly to `tox < 0.30` and `jump_alert < 0.15` preserved `+\$21.86` balanced gains while cutting Live Final loss to `-\$3.51` (`9/10` wins).
