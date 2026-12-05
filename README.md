# Yubi Engineering Campus Challenge — Problem 3: Adversarial Market-Making Agent & Live Tournament Arena

An automated, microstructure-aware **Adversarial Adaptive Market-Making Agent (AAMM)** paired with a deterministic **Central Limit Order Book (CLOB)** exchange and a real-time **Bonus Track Head-to-Head Tournament Arena** (CLI, Historical CSV Replay, Remote WebSocket Client, and Live Dashboard).

## Architecture Overview

```
yubi-challenge-3/
├── README.md                  # Execution guide, architecture flow, and commands
├── SUBMISSION.md              # Technical report (strictly <= 800 words)
├── Dockerfile                 # Reproducible container build (Python 3.10.14-slim)
├── Makefile                   # One-command automation targets
├── pyproject.toml             # Pinned project metadata and pytest config
├── requirements.txt           # Strictly pinned runtime dependencies
├── src/
│   ├── core/                  # Fixed-point integer tick/micro-dollar accounting & domain types
│   ├── exchange/              # O(log P) SortedDict CLOB, FIFO queue preservation & conservation engine
│   ├── simulation/            # GARCH + Merton jump-diffusion, adversarial bots, L2 CSV replay
│   ├── agent/                 # AAMM: Spoof-filtered microprice, Kalman, VPIN, markout, multi-tier + IOC, RiskGuard
│   ├── competitors/           # Tournament rivals (Vanilla AS, Inventory Skew, OBI Momentum, Undercutter, Naive)
│   ├── tournament/            # Multi-agent arena, metrics profiler, remote WebSocket client & bot registry
│   ├── ui/                    # Starlette + WebSocket dashboard (Single Round, 6-Round Championship, Export)
│   └── cli.py                 # Unified CLI (`run`, `benchmark`, `serve`, `replay`, `connect`)
└── tests/                     # 24 automated tests covering CLOB, invariants, toxicity, replay, UI, and extensions
```

### Execution Flow
1. **Fundamental & Regime Engine (`src/simulation/`)**: Advances latent price $S_t$ via GARCH(1,1) + Merton jump-diffusion and dispatches exogenous counterparties (`InformedSniper`, `SpooferLayeringBot`, `PredatorSweeper`, `NoiseFlowTrader`), or replays historical L2 CSV data (`HistoricalReplayArena`).
2. **Pre-Quote Adverse Selection**: Snipers pick off stale $t-1$ resting quotes after jumps; spoofers inject fake L2 depth prior to quoting.
3. **Agent Microstructure Pipeline (`src/agent/`)**: Each MM observes only public `BookSnapshot` and own fills (`AgentSnapshot`). `AAMM` computes:
   - Spoof-attenuated L2 microprice -> Jump-aware 1D Kalman fair value $\hat{S}_t$ -> Bipower/EWMA $\hat{\sigma}_t$ & arrival decay $\hat{\kappa}_t$.
   - Deadzone-filtered VPIN, rolling `cancel/add` spoof scores, and multi-horizon realized markout loss.
   - Avellaneda-Stoikov / Guéant-Lehalle-Tapia reservation price + asymmetric toxicity widening + multi-tier calm quoting + toxic one-sided fade + emergency `IOC` unwind + `RiskGuard` (`POST_ONLY`, $|q| \le Q_{\max}$, non-crossed quotes, drawdown circuit breaker).
4. **CLOB Matching & Audit (`src/exchange/`)**: Executes diff-updated quoting (preserving FIFO queue priority on unchanged levels), deterministic matching with Self-Trade Prevention, and per-step integer conservation verification ($\sum q_a = 0$, $\sum \text{cash}_a + \text{fee\_pool} = \sum \text{cash}_{a,0}$).

## One-Command Execution Routine

Run the complete multi-regime benchmark suite, Bonus Track tournament, and invariant verification (~16 seconds):

```bash
python -m src.cli run
```

Or via `make` / `docker`:

```bash
make run
```

```bash
docker build -t yubi-adversarial-mm . && docker run --rm yubi-adversarial-mm
```

## Additional Commands

- **Run Automated Test & Invariant Suite** (24 tests):
  ```bash
  python -m unittest discover -s tests -v
  ```
- **Launch Live Bonus Track Tournament Web Dashboard** (Single-round Live, 6-Round Championship, Custom Bot Registration, JSON Export):
  ```bash
  python -m src.cli serve --host 127.0.0.1 --port 8000
  ```
- **Replay Historical L2 CSV Data**:
  ```bash
  python -m src.cli replay --generate-sample --csv-path reports/sample_l2.csv
  ```
- **Connect AAMM to a Remote Bonus Track WebSocket Exchange**:
  ```bash
  python -m src.cli connect --url ws://localhost:9000/ws --token YOUR_TOKEN
  ```
