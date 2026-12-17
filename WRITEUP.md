# Deep Hedging under Transaction Costs: what a neural network adds to a futures-option hedge, and where it breaks

Ayushmaan Jerath · December 2026 · code, records and every number below: this repository

## 1. The question

A trader short an option on a futures contract hedges with the futures. Textbook theory says hold Black-76 delta and rebalance continuously. A real desk rebalances daily, pays a bid-offer on every trade, and faces volatility that moves. Each friction breaks the textbook answer, and the classical fixes (Leland's cost-adjusted volatility, Whalley and Wilmott's no-trade band) each address one friction under assumptions of their own.

Deep hedging (Buehler, Gonon, Teichmann and Wood, 2019) asks a different question: instead of deriving a hedge from a model, can a neural network learn the hedging policy directly, by minimising the risk of the hedged P&L across simulated paths, with every friction included? This project rebuilds that experiment for a one-month at-the-money call on a futures contract, extends it to the commodity-standard average price option, and then deliberately breaks it.

The headline claim is stated with its frictions throughout. With zero transaction costs and a complete market, Black-76 delta is optimal and the network cannot and should not beat it. Every advantage reported below exists because of a friction: transaction costs, or volatility risk that futures cannot hedge.

## 2. Set-up

**Market and contract.** Futures at 100, a short 30-trading-day at-the-money call (strike 100), daily rebalancing, zero drift (so hedging is not contaminated by speculation), zero rates. Volatility 30% under geometric Brownian motion, or Heston stochastic volatility for Phase 3. Proportional costs of 0, 5, 10, 20 and 50 basis points, charged on every trade including the opening trade and the expiry unwind.

**Objective.** The network minimises the entropic risk of the terminal P&L, (1/λ)·log E[exp(−λ·P&L)] with λ = 1. That is equivalent to maximising exponential utility, which is also the utility behind the Whalley-Wilmott band, so the network and its main benchmark share one risk preference. It is never trained on squared hedging error, which would turn the problem into a regression on delta. Results are reported in entropic risk and in CVaR 95% and 99%, the measures a risk manager reads.

**Network.** Two hidden layers of 64 units, the same weights on every date. Inputs: log-moneyness, time to expiry and the position currently held. The last of these is essential: a network that does not know what it holds cannot know what a trade costs, and so cannot learn to wait. Under Heston the current variance is added. For average price options, the fixings so far are added.

**Benchmarks**, strongest first: a Whalley-Wilmott no-trade band whose width is re-calibrated for daily rebalancing on validation paths (the textbook band is too wide and loses to plain delta at low costs); a Leland delta; daily Black-76 delta (a straw man under costs, never the basis of a claim); no hedge. Under stochastic volatility every benchmark is given the true current volatility, which flatters them relative to a desk that must estimate it.

**Discipline.** Separate training, validation and test paths with separate seeds. The test set is touched once per experiment, and strategies are compared on identical paths. A difference is claimed only when a paired-bootstrap 95% interval excludes zero. From Phase 2's second attempt onward, each gate was written down and pushed to GitHub before training, and the training code refused to run until it was.

## 3. Results

**Zero cost: the network recovers delta, and ties it.** Trained without costs, the network's hedge sits within 0.020 of Black-76 delta (root-mean-square, states with five or more days left). Its entropic risk ties delta's (difference −0.004, interval −0.011 to +0.003). As theory requires, there is nothing to beat. Its hedge is slightly flatter than delta, which trades a little dispersion for a thinner loss tail. That is a different point on a flat objective, not an improvement.

**Transaction costs: lower risk than the best classical band at every cost.** At every cost from 5 to 50bp, the network's entropic risk is 2-4% below the calibrated Whalley-Wilmott band and its CVaR 99% is 9-11% lower, all significant. It pays slightly more in transaction costs (mean P&L 0.004-0.034 lower) to buy a thinner loss tail. Chart 1 shows the trade-off at 20bp: the bodies of the distributions are nearly identical, and the difference lives in the worst 5% of paths. Chart 3 shows the network with the thinnest tail at every cost. Against Leland, its CVaR 99% lead is roughly constant (about 0.2); against the band and delta it widens with cost. Which classical benchmark is strongest depends on the measure: Leland has the thinner tail on CVaR, while the calibrated band wins on entropic risk.

![Chart 1: P&L distributions at 20bp](outputs/phase6/chart1_pnl_distributions.png)

![Chart 3: CVaR against cost](outputs/phase6/chart3_cvar_vs_cost.png)

**What it learned: a soft band, not a hard one.** Nothing about a band was coded. Chart 2 plots the network's hedge against delta, coloured by where yesterday's position stood. At 5bp the hedge hugs delta. At 50bp it splits: positions that were above delta stay above it, positions that were below stay below, and the network moves only part of the way back. That is hysteresis, the signature of a no-trade region. But it is a soft band (partial adjustment) rather than the hard band theory prescribes, and the pre-registered test for a hard band failed twice, so the Phase 2 gate is recorded as partial. The working explanation is that the objective is flat near the optimum, so a smooth approximation costs little.

![Chart 2: network hedge against Black-76 delta](outputs/phase6/chart2_hedge_vs_delta.png)

**Stochastic volatility: an advantage even at zero cost.** Under Heston, volatility risk cannot be hedged with futures alone, the market is incomplete, and delta is no longer optimal. The network beats delta at the true current volatility by about 7% at zero cost, and beats the re-calibrated band at every cost, in a metals-like regime (price-volatility correlation −0.5) and an energy-like one (+0.3), all significant. It learned a skew-adjusted delta: below Black-76 delta in the put-skew regime, above it in the call-skew regime, matching the sign of the minimum-variance correction and 40-75% of its size.

**Average price options: right behaviour, no edge.** On a monthly-average call, the network learned the mechanical roll-off unaided: as each fixing locks in, it unwinds to within about 0.01 of the theoretical schedule. But the desk-standard Levy approximation is almost exact for this contract, and the network lost to it by about 7% at zero cost and 2-3% at 5-20bp, tying at 50bp. The mechanism is arithmetic. A hedge error of about 0.014 a day, exposed to daily futures moves of about 1.9 over 30 days, adds about 0.01 of entropic risk, which is most of the gap. Under stochastic volatility the result held, because averaging damps volatility risk: knowing today's volatility is worth about 6% of risk for an average price option against 28% for the vanilla. The lesson that runs through the project: the network earns its keep only where the classical model is materially wrong.

## 4. Limitations

**Out of regime: what happens when the world moves.** The networks above were trained at 30% volatility. Used unchanged in a 50% market, the cost-trained networks carried 2.9 times the risk of a hedge at the true volatility (excess +1.59 at zero cost, all costs significant). The failure is not mysterious, and mostly not about machine learning. Regressing the network's hedge error on that of a classical desk still marking 30% gives a slope of 0.86 and an R-squared of 0.96: the network hedges like a 30% model because volatility is not one of its inputs, which is exactly the mistake any stale model makes. The genuinely machine-learning-specific failure is extrapolation. On prices further from the strike than any training path reached (about 1% of 50% states), the network produced impossible hedges 53% of the time, such as short futures against a short call. Those cost under 1% of the damage, and an output guardrail catches them. The regime error is the expensive one, and it passes every output check, because the hedges look perfectly sensible.

![Phase 5: where the 30% network fails in a 50% market](outputs/phase5/exp1_where_it_fails.png)

Both fixes work. Retrained at 50%, the network again beats the true-volatility benchmarks at every cost. Better, a single network given volatility as an input and trained across 20-60% matched the retrained one without any retraining, at no cost in a normal 30% market. Trained only on 20-40%, it still tied the true-volatility hedge at 50%, but that was one modest step past its training range. Further out, it should be expected to fail. Six of seven pre-registered predictions held. The one that failed (how much better than the stale desk the network would be) failed because the registered range was narrower than its own measurement noise.

![Phase 5: how much of the damage each fix removes](outputs/phase5/phase5_fixes.png)

**What this project does not show.**

- **Simulated markets only.** GBM and Heston with known parameters. Real futures have jumps, volatility of volatility, term structure, roll and fat tails, and a real regime change is not a clean step from 30% to 50%.
- **Volatility is given, not estimated.** Under Heston and in the volatility-aware networks, both the network and the benchmarks see the true volatility. A desk must estimate it, and the effect of estimation error is untested.
- **One training run per network.** Every network was trained once from one random initialisation. The bootstrap intervals capture noise in the test paths, not variation from retraining. The smallest edges (about 0.011 at 5-10bp) are significant on the test set but untested across training seeds.
- **One contract shape.** One strike, one 30-day maturity, one position (short). No portfolio, no early exercise, no vega hedge with a second option.
- **A stylised cost model.** Proportional costs only. No bid-offer that widens in stress, no market impact, no minimum lot size, no carry or margin financing.
- **Fixed risk aversion.** λ = 1 was frozen for a 30% world. At 50% the same λ makes the objective more tail-focused, which inflates the network's edge over delta there.
- **Process lapses, disclosed in the README.** The first Phase 2 gate was recorded on GitHub only after its run. The Phase 4 foundation thresholds were set after seeing early gaps (and failed on noise; a declared re-run passed). An early README overstated how fully the notebooks had been re-run, which was later corrected. In Phase 5, the test-scoring cell was executed on a copy before the recorded run, to verify it.

## 5. What I would tell a desk

A learned hedging policy is a serious challenger where the classical model is materially wrong: trading costs that make "hedge to delta every day" expensive, and volatility risk that futures cannot remove. There it found a lower-risk policy than the best calibrated classical alternative, and its behaviour (a soft no-trade band, a skew-adjusted delta) is explainable in classical terms. Where the classical model is already nearly right, as Levy is for average price options, it adds approximation error and nothing else. Its biggest operational risk is not exotic machine-learning behaviour but the oldest one on a desk, a model calibrated to yesterday's market, and that risk is managed the same way: give it the market state as an input, monitor the regime, and guardrail its outputs. Used that way, as a challenger model run alongside the desk standard, it earns a place. Used as a black box replacement, it does not.

---

*Built in Python (PyTorch, NumPy, SciPy) on a CPU. Notebooks 01-07 reproduce every number; outputs/results_log.csv holds one row per run and strategy; each phase's gate, pre-registration and test record is in outputs/. Based on Buehler, Gonon, Teichmann and Wood, "Deep Hedging", Quantitative Finance 19(8), 2019.*

*Ayushmaan  Jerath, December 2026.*