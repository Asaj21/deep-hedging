# Deep Hedging under Transaction Costs

A neural network that learns an option hedging policy directly from simulated paths, instead of computing a delta from a pricing model. It is evaluated against standard hedging strategies once proportional transaction costs, discrete rebalancing and stochastic volatility are included, and on the commodity-standard average price option.

Based on Buehler, Gonon, Teichmann and Wood, "Deep Hedging", Quantitative Finance 19(8), 2019 (arXiv:1802.03042), following the experiment design of Sections 5.2 and 5.3, with an extension to commodity average price options.

Author: Ayushmaan Jerath

**Start here: [WRITEUP.md](WRITEUP.md)**, a 3-4 page summary of the results and their limitations, with charts. This README is the full technical record.

## Headline results

Phase 2 (GBM, daily rebalancing, proportional costs). On 50,000 untouched test paths, the network's hedge of a short at-the-money call had significantly lower risk than a Whalley-Wilmott no-trade band calibrated to daily rebalancing, at every cost level from 5 to 50bp: entropic risk 2-4% lower and CVaR 99% 9-11% lower (paired bootstrap, 95% confidence intervals excluding zero). It pays slightly more in transaction costs to obtain a thinner loss tail, and it learned a soft band (partial adjustment) rather than the textbook hard no-trade band. At zero cost it ties Black-76 delta on the risk measure it was trained on, as it should.

Phase 3 (Heston stochastic volatility; benchmarks given the true current volatility). With futures as the only hedge, volatility risk cannot be hedged, so Black-76 delta is no longer optimal even at zero cost. The network beat it by about 7% at zero cost and beat a re-calibrated Whalley-Wilmott band at every cost level, in both a metals-like regime (price-vol correlation -0.5) and an energy-like regime (+0.3), all significant. It learned a skew-adjusted delta: below Black-76 delta in the put-skew regime and above it in the call-skew regime, matching minimum-variance theory in sign and at 40-75% of its size.

Phase 4 (average price option, the commodity-standard contract). The network learned the option's mechanical roll-off on its own, holding within about 0.01 of the theoretical schedule as each daily fixing locked in. But under GBM the desk-standard Levy approximation is almost exact, and the network lost to it by about 7% at zero cost and 2-3% at 5-20bp, tying at 50bp: small hedge errors cost risk when there is nothing to improve. Under stochastic volatility the result was the same, because averaging damps volatility risk and leaves little for the network to exploit; its only win was at 50bp. The boundary this sets: the network adds value where the classical model is materially wrong (transaction costs, unhedgeable volatility risk on a vanilla), not where it is already nearly right.

Phase 5 (limitations: trained at 30% volatility, used in a 50% market). The Phase 2 networks, which have no volatility input, nearly tripled their risk relative to a hedge at the true volatility, and made 86% of the same error as a classical desk still marking 30% (R-squared 0.96): a stale-model failure that any model calibrated to 30% shares, not one specific to machine learning. The machine-learning-specific failure, extrapolation to prices never seen in training, produced impossible hedges (short futures against a short call) on 53% of those states but cost under 1% of the damage, and a simple output guardrail catches it; the regime error passes every output check. Both fixes worked: retraining at 50% restored the Phase 2 advantage at every cost, and a single network given volatility as an input, trained across 20-60%, matched the retrained one without retraining, at no cost in a normal 30% market. Six of seven pre-registered predictions held.

## The problem

A short option is hedged with futures, rebalanced daily. Terminal P&L per unit of option:

PnL = premium - payoff + sum over t of delta_t * (F_{t+1} - F_t) - sum over t of c * |delta_t - delta_{t-1}| * F_t

With no costs and continuous trading, the Black-76 delta is the optimal hedge. With proportional costs c > 0, every rebalance costs money. The optimal policy then trades less, leaving a band of holdings it is content to keep. The question is whether a network can learn that policy without being told its form.

Headline claims are always stated with their frictions. In a complete market at zero transaction cost the network cannot and should not beat the Black-76 delta hedge; under stochastic volatility, where the market is incomplete, it can.

## Design choices

1. Loss: entropic risk measure, rho(X) = (1/lambda) * log E[exp(-lambda * X)]. It is smooth, so it trains cleanly, and it penalises losses more than it rewards gains. The model is never trained on mean squared hedging error, which would reduce the problem to a regression on delta.

2. One lambda for the network and the Whalley-Wilmott benchmark. Minimising the entropic risk measure is equivalent to maximising exponential utility with risk aversion lambda. The Whalley-Wilmott no-trade band is derived under exponential utility. Both therefore use the same lambda, defined once in the experiment config and read by both. This makes the main comparison apples-to-apples: same risk preference, same frictions, different method.

3. Reported risk metrics: CVaR at 95% and 99% of the hedged loss, alongside mean and standard deviation of P&L, turnover and the share of days with a trade. Training uses the entropic measure; reporting uses what a risk manager reads. Differences between strategies are only claimed when a paired bootstrap 95% confidence interval excludes zero.

4. Network state: log-moneyness, fraction of maturity remaining, current holding delta_{t-1}; under stochastic volatility, current variance divided by its long-run level; for average price options, the running average of fixings relative to the strike, the fraction of fixings elapsed and the locked exposure. The current holding is essential: without it the network cannot know what a trade would cost, and no-trade behaviour cannot emerge.

5. Network: feedforward, 2 hidden layers of 64 units, ReLU, weights shared across time steps, unconstrained output (nothing contract-specific is built in). Adam optimiser, learning rate 1e-3, batches of 1,024 paths, 100,000 training paths.

6. Futures simulated with zero drift. Futures are martingales under the pricing measure, and their real-world drift over a one-month horizon is small. With non-zero drift, a risk-averse optimiser adds a directional position on top of the hedge (demonstrated in Phase 1), which would contaminate the comparison with delta. Zero drift isolates hedging from speculation.

7. Zero interest rate in the hedging simulations. Futures are margined daily and financing over a 30-day horizon is second order. This removes premium interest, margin financing and hedge tailing, so P&L reflects hedging alone; the omission of carry is noted as a limitation. The pricer itself supports a non-zero rate and is tested with one.

8. Transaction costs are charged on the opening trade at day 0 and on unwinding the hedge at expiry, identically for every strategy. This is the conservative choice; physical settlement into offsetting futures would remove the unwind cost on in-the-money paths.

9. Futures paths are simulated exactly in log space under GBM, F_{t+1} = F_t * exp(-0.5 sigma^2 dt + sigma sqrt(dt) Z), rather than by an Euler step: no discretisation bias and no negative prices. Under Heston, prices use a log-Euler step and variance a full-truncation Euler step, with 8 substeps per trading day, validated against Heston's closed-form price.

10. Three separate path sets with separate seeds. Training paths fit the weights; validation paths choose the best epoch and calibrate benchmark parameters (so they are slightly used by both sides); a test set, touched once per experiment, produces every reported number. Strategies are always compared on the identical test paths.

11. The strongest available benchmark. The textbook Whalley-Wilmott band assumes continuous monitoring; under daily rebalancing the hedge already drifts between dates, so the textbook band is too wide and loses to plain daily delta at low costs. The band width is therefore scaled per cost level, with the scale chosen on validation paths before any test evaluation. Both the calibrated and textbook bands are reported.

12. Network output. In Phase 1 the network outputs the hedge level. From Phase 2 the primary network outputs the trade (new hedge = previous holding + output), so that not trading means outputting zero; it was chosen over the level-output network because it scored better on validation at every cost, before the test set was used. Both are reported in Phase 2.

13. Under stochastic volatility every benchmark is computed at the true current volatility on each date (1% floor), not a fixed 30%: the strongest version. A constant-30% version is reported as a reference for a desk that ignores moving volatility. This flatters the benchmarks relative to practice, where volatility must be estimated; the network is given the same true variance.

14. Average price options are benchmarked with the Turnbull-Wakeman / Levy moment-matching approximation (Black-76 on an adjusted strike), validated against Monte Carlo on both price and pathwise delta, with a Whalley-Wilmott-form band built on the option's own Levy gamma and calibrated on validation paths.

15. Out-of-regime degradation (Phase 5) is measured as excess risk over an oracle hedging at the true volatility, not as raw risk, because every strategy is riskier in a more volatile market. The fair comparison for a network without a volatility input is a "stale desk" (delta or band still at the old volatility): same information, different method. Volatility-aware networks take sigma/0.30 as an extra input, are trained on paths whose volatility is drawn per path, and have each path's fair premium netted against its payoff.

## Baseline parameters (fixed)

- Underlying: futures, F0 = 100
- Options: European call, K = 100 (Phases 0-3); average price call on 30 daily fixings, K = 100 (Phase 4)
- Volatility: 30% annualised (GBM); Heston with v0 = theta = 0.09, kappa = 2, xi = 0.5; Phase 5 tests at 50%
- Maturity: 30 trading days, rebalanced daily (252 trading days per year)
- Transaction cost grid: c in {0, 5, 10, 20, 50} basis points of notional per unit traded, one way
- lambda = 1.0, frozen at the end of Phase 1, before any Phase 2 training
- Seeds: training 42, validation 43, test 44

## Benchmarks, in order of seriousness

1. No hedge: the floor.
2. Black-76 delta (Levy delta for average price options), rebalanced every step: a straw man under costs. No result claims victory against this alone.
3. A no-trade band around delta, trading to the nearest band edge when outside it; band width calibrated to daily rebalancing (textbook width also reported). The main benchmark.
4. Leland-adjusted volatility delta hedge (round-trip cost 2c), for vanilla options.

## Phases and gates

No phase begins until the previous gate passes.

Phase 0 - Foundations. Black-76 pricer, Greeks, Monte Carlo, discrete delta-hedging simulator.
Gate (all three must pass):
- Put-call parity, C - P = exp(-rT) * (F - K), and its delta form, delta_call - delta_put = exp(-rT), hold to within 1e-12 across a grid of strikes (50-150), maturities (1 day to 2 years), vols (10%-100%) and rates (0%, 5%).
- Monte Carlo prices agree with the closed form across 36 independent tests (strikes 80-120, calls and puts, 1 and 6 month maturities, r = 5%). Because many tests are run, a Bonferroni correction is applied: the family-wide chance that a correct pricer fails the gate is set at 1%, giving a per-test threshold of about 3.6 standard errors. Without the correction, a correct pricer would fail a 3-standard-error test on at least one of 36 options about 9% of the time. This correction was made before the test was run. Strikes are limited to 80-120 because deep out-of-the-money estimates rest on too few in-the-money paths for the standard-error approximation to hold.
- The pricer reproduces Hull's published Black's-model futures option example (F = K = 20, r = 9%, T = 4 months, vol = 25%; published 1.12, to 2 decimals).
Secondary (not gating): agreement with CME settlement premiums on near-the-money, European-style strikes, using CME's settlement implied volatility. This tests consistency with CME's conventions; it is not an independent market test, since CME derives premiums from its own volatility surface.

Phase 0 result: PASSED.
- Put-call parity: max price gap 2.8e-14 over 672 combinations.
- Monte Carlo: max deviation 1.91 standard errors against a threshold of 3.64; none beyond 3.
- Hull example: 1.1166 against published 1.12.
- Discrete delta hedge of a short ATM call (30% vol, 30 trading days, 20,000 paths): P&L standard deviation 0.647 with daily rebalancing and 0.329 with 4x daily, against Derman-Kamal predictions of 0.667 and 0.334. At 10bp costs, mean P&L is -0.27 with daily rebalancing and -0.45 with 4x daily: halving hedging error by trading more raises cost by about two thirds. Re-run weeks later from the same seed, these reproduced to four decimals.
- Record: outputs/phase0/gate_results.json. CME secondary check deferred.

Phase 1 - Zero-cost replication. GBM paths, no transaction costs. The network should approximately recover the Black-76 delta. Tolerance, fixed before training:
- Error is measured as network hedge minus Black-76 delta, at every (time, price) state visited on held-out test paths (seed 44, 50,000 paths, never used for training or model selection).
- Reported as a table of RMSE bucketed by log-moneyness ln(F/K): below -0.10, -0.10 to -0.03, -0.03 to 0.03, 0.03 to 0.10, above 0.10; and by days to expiry: 30-21, 20-11, 10-5, 4-1.
- Pass requires all three: (a) pooled RMSE no greater than 0.05 (five delta) over states with 5 or more days to expiry; (b) every bucket with |ln(F/K)| no greater than 0.10 and 5 or more days to expiry has RMSE no greater than 0.08; (c) standard deviation of terminal hedged P&L within 10% of the daily Black-76 delta hedge.
- The 1-4 days to expiry buckets are reported but not gated: near expiry, at-the-money delta approaches a step function and any discrete-time hedger deviates there.

Phase 1 result: PASSED.
- Training: 100,000 paths, 40 epochs, 1.2 minutes on CPU. Best validation entropic risk 0.2386 against 0.2325 for Black-76 delta on the same paths.
- Gate: (a) pooled RMSE 0.020; (b) worst near-the-money bucket 0.042; (c) P&L standard deviation ratio 1.078. Largest error 0.071, at the money in the last 4 days (ungated, as pre-registered).
- Errors are smallest at the money far from expiry (0.007) and grow towards expiry near the money, where gamma rises and delta steepens.
- The network's hedge is slightly flatter than delta: it over-hedges below the strike and under-hedges above it. On test paths, a paired bootstrap (1,000 resamples) gives entropic risk difference -0.004 (95% CI -0.011 to +0.003), a tie on the training objective; standard deviation +0.050 (significant); CVaR 95% -0.099 and CVaR 99% -0.233 (both significant). At equal entropic risk the network's P&L has a thinner left tail and more dispersion. This is a different point on a near-flat objective, not an improvement on Black-76 at zero cost; the mechanism behind the flattening is not established.
- Drift experiment (exaggerated drift of 50% a year, zero cost): the network added a speculative position of 0.050 futures per option against Merton's prediction mu / (lambda sigma^2 F) of 0.054. It recovered the size but not the 1/F shape. Its entropic risk fell to 0.067 against 0.243 for delta, purely from speculation; this is why every headline comparison uses zero drift.
- Lambda sizing: with lambda = 1, the Whalley-Wilmott half-band at the money with 30 days left is 0.061-0.076 futures at 10-20bp, about 0.8-1.0 typical daily delta moves, so every day carries a genuine trade-or-wait decision. The pre-registered rule (band between 0.5 and 2 daily moves at 10-20bp) admitted lambda in {0.3, 1, 3}; lambda = 1 is central. Its variance charge on the zero-cost delta hedge is 5% of the premium. Lambda = 1.0 is frozen for all later phases.
- Records: outputs/phase1/ (config.json, gate_results.json, training_history.csv, hedge_net_zero_cost.pt, phase1_diagnostics.png, lambda_sizing.csv) and outputs/results_log.csv.

Phase 2 - Transaction costs. Proportional costs of 5, 10, 20 and 50bp, entropic loss with lambda = 1, benchmarks 3 and 4, one network per cost level trained from scratch on identical paths.
Gate (as specified): a no-trade band emerges without being coded, with visible hysteresis. Operationalised as four criteria, measured on validation paths by probing each network at F = 95, 100 and 105 with 20 days left (a trade below 0.005 futures counts as no trade): (1) band half-width at 10, 20 and 50bp more than twice a zero-cost control's; (2) half-width rising with cost; (3) at least 95% of out-of-band trades pointing back towards the band; (4) hysteresis slope (regression of hedge minus delta on previous holding minus delta) above the control's at every cost.

Benchmark calibration: on validation paths, the Whalley-Wilmott band-scale grid {0, 0.125, 0.25, 0.375, 0.5, 0.75, 1} gave best scales 0.25, 0.375, 0.5 and 0.5 at 5, 10, 20 and 50bp (saved before any test evaluation). The optimal band is far narrower than the textbook band because daily rebalancing already supplies slack; the textbook band loses to daily delta at 5-10bp and beats it at 20-50bp.

Phase 2 result: gate PARTIAL - hysteresis emerged; a hard no-trade band did not.
- Attempt 1 (network outputs the hedge level, 40 epochs): criteria 3 and 4 passed, 1 and 2 failed. Band half-widths at F = 100 were 0.006, 0.0055 and 0.009 at 10, 20 and 50bp, against a control of 0.0045. These criteria were set before the run but recorded on GitHub only afterwards.
- Attempt 2, pre-registered and pushed to GitHub before training (outputs/phase2/attempt2_preregistration.json): the network outputs the trade, so not trading means outputting zero; 80 epochs; a stricter control (the larger of a level-output and a trade-output zero-cost network). Criteria 3 and 4 passed; criterion 1 failed (0.0055, 0.0060 and 0.0090 against a threshold of 0.0100); criterion 2 nominally passed, but the differences (0.0005) are at the probe's resolution and are not counted.
- What emerged instead is a soft band: partial adjustment towards a target, with a hysteresis slope rising with cost (0.18, 0.26, 0.37 and 0.55 at 5, 10, 20 and 50bp, against 0.11-0.13 for the controls), and a target flattened towards 0.5 like a Leland delta, more so at higher cost. The same policy emerged under both output parameterisations. Theory says the exact optimum under proportional costs is a hard no-trade region; the working hypothesis is that the objective is flat near that optimum, so a smooth approximation loses little. No third attempt was made.
- Test verdict (seed 44, 50,000 paths, first use in Phase 2; primary network = attempt 2, chosen on validation):

| Entropic risk | 0bp | 5bp | 10bp | 20bp | 50bp |
|---|---|---|---|---|---|
| Black-76 delta | 0.240 | 0.388 | 0.537 | 0.842 | 1.800 |
| Leland | 0.240 | 0.380 | 0.519 | 0.794 | 1.610 |
| Whalley-Wilmott, textbook | 0.240 | 0.420 | 0.558 | 0.807 | 1.496 |
| Whalley-Wilmott, calibrated | 0.240 | 0.373 | 0.499 | 0.741 | 1.430 |
| Network (primary) | 0.231 | 0.362 | 0.488 | 0.723 | 1.370 |

- Paired bootstrap, network minus calibrated Whalley-Wilmott (1,000 resamples): entropic risk -0.011, -0.011, -0.018 and -0.060 at 5, 10, 20 and 50bp; CVaR 95% -0.10 to -0.26; CVaR 99% -0.21 to -0.41; all 95% intervals exclude zero. Mean P&L is 0.004-0.034 lower for the network (it pays slightly more in costs) and its standard deviation is higher at 5-10bp and lower at 20-50bp. The network trades on about 85% of days against 50-75% for calibrated Whalley-Wilmott.
- At zero cost the network's loss tail is already thinner than delta's (CVaR 95% 1.42 against 1.51), so part of the low-cost advantage is tail-shaping rather than cost management; the cost-specific advantage shows in the gap growing with cost. All results are under GBM with the benchmarks given the true volatility.
- Records: outputs/phase2/ (config.json, ww_band_scales.json, ww_band_scale_sweep.csv, attempt-1 and attempt-2 networks, histories, gate records and charts, attempt2_preregistration.json, phase2_test_results.csv, phase2_test_bootstrap.csv, phase2_test_comparison.png) and outputs/results_log.csv.

Phase 3 - Stochastic volatility (Heston). Heston with v0 = theta = 0.09 (30% vol), kappa = 2, xi = 0.5 (Feller condition satisfied); price-vol correlation rho = -0.5 (metals-like put skew) decides the gate, rho = +0.3 (energy-like call skew) is a declared robustness check against the same criteria. Network as in Phase 2 plus current variance in the state; one network per cost and rho; all benchmarks at the true current volatility, with the Whalley-Wilmott band re-calibrated per cost and rho on Heston validation paths.
Foundation gate: Heston Monte Carlo against the closed-form (characteristic-function) price, 36 tests with independent seeds, Bonferroni threshold 3.64 standard errors.
Gate (pre-registered and pushed before training; the training cell refused to run otherwise): (1) at zero cost, network entropic risk no worse than delta at the true volatility (upper end of the bootstrap interval <= 0); (2) network below calibrated Whalley-Wilmott at 3 or more of the 4 cost levels, with intervals excluding zero; (3) hysteresis slope rising with cost.

Phase 3 result: PASSED; robustness run also passes.
- Foundation gate: max deviation 2.40 standard errors against 3.64; none beyond 3.
- Knowing today's volatility is worth 28-35% of risk at zero cost (delta at the true vol against delta at a constant 30%), and unhedgeable volatility risk roughly doubles hedged risk relative to GBM.
- Test verdict (seed 44, 50,000 paths per rho), network minus benchmark in entropic risk: rho = -0.5: -0.037 at zero cost against delta, then -0.036, -0.035, -0.042 and -0.079 at 5, 10, 20 and 50bp against calibrated Whalley-Wilmott; rho = +0.3: -0.033, then -0.037, -0.046, -0.060 and -0.144. All intervals exclude zero. CVaR 99% is lower by 0.17-0.52. Hysteresis slopes rise with cost (rho = -0.5: 0.28, 0.29, 0.41, 0.55).
- Mechanism: at zero cost the network holds less than delta at rho = -0.5 (at the money -0.022) and more at rho = +0.3 (+0.026): a skew-adjusted delta, matching the sign of the minimum-variance correction and 40-75% of its size, shrinking at high volatility as theory predicts. Away from the money this shift is superimposed on the flattening seen under GBM.
- Caveats: at low cost most of the advantage is handling volatility risk rather than cost management; the network still pays slightly more in costs than Whalley-Wilmott; both the network and the benchmarks are given the true current variance, which a desk must estimate; robustness was tested across rho only; under Heston the hysteresis slope is inflated by a persistent volatility-driven offset, so its rise with cost is meaningful but its level is not pure hysteresis.
- Records: outputs/phase3/ (foundation_gate.json, foundation_gate_tests.csv, preregistration.json, ww_band_scales_heston.json, sweep and reference CSVs, ten networks and histories, training_summary_heston.csv, phase3_test_results.csv, phase3_test_bootstrap.csv, gate_results.json, phase3_test_comparison.png) and outputs/results_log.csv.

Phase 4 - Commodity extension: average price option. An average price call, strike 100, on the arithmetic mean of 30 daily futures settlements over the option's life, under GBM at 30% on the same price paths as Phase 2 (same market, different contract). State adds the running average of fixings relative to the strike, the fraction of fixings elapsed and the locked exposure. Benchmark: Levy delta, daily and with a calibrated no-trade band built on the option's Levy gamma.
Foundation gate: Levy price and delta against Monte Carlo (pathwise delta) at 0, 10 and 20 fixings done and strikes 90-110; price gap <= 0.02, delta gap <= 0.01. The first run (200,000 paths per test) failed on one price gap of 0.0245, because its Monte Carlo noise (3 standard errors ~0.035) exceeded the tolerance; the thresholds had been set after seeing the inception gaps. A declared re-run with ten times the paths, the same thresholds and new seeds passed: max price gap 0.0118 (inside its noise), max delta gap 0.0018. The finer test also showed Levy's genuine small error: it underprices out-of-the-money average price calls by about 1-4% (at most 0.008). Both runs are kept.
Gate (pre-registered and pushed before training): (1) zero-cost accuracy, RMSE of network minus Levy delta <= 0.05 over states with 5 or more fixings left, and entropic risk no worse than the Levy-delta hedge; (2) unwind schedule, the zero-cost network's mean hedge within 0.05 of (30 - fixings done)/30 on deep in-the-money states (Levy probability > 0.97) and within 0.05 of zero on deep out-of-the-money states (< 0.03), on every date with at least 200 such states; (3) entropic risk below the calibrated band at 3 or more of the 4 cost levels.

Phase 4 result: gate PARTIAL - the roll-off was learned; no advantage over a near-exact benchmark.
- An average price option is about half as risky to hedge as the vanilla (Levy-delta hedge entropic risk 0.115 against 0.24), because averaging damps volatility (effective volatility about sigma/sqrt(3)) and its gamma collapses as fixings lock in.
- Criterion 2 passed: the network learned the roll-off on its own, within about 0.012 of (30 - t)/30 on deep in-the-money states from day 5 and near zero on deep out-of-the-money states.
- Criterion 1 failed on risk: RMSE against Levy delta was 0.014 (passing), but entropic risk was 0.0078 higher than the Levy hedge at zero cost (95% CI +0.006 to +0.010). A daily hedge error of about 0.014, exposed to a daily futures move of about 1.9 for 30 days, adds about 0.021 of P&L variance, roughly +0.01 of entropic risk, which accounts for most of the loss.
- Criterion 3 failed (0 of 4): the network was 0.006-0.007 worse than the calibrated band at 5-20bp and tied at 50bp. Test entropic risk: Levy delta 0.109/0.201/0.293/0.478/1.044, calibrated band 0.109/0.196/0.277/0.432/0.865, network 0.117/0.202/0.285/0.439/0.862 at 0/5/10/20/50bp.
- Declared extension, pre-registered with written predictions before any work on it: the same contract under Heston (rho = -0.5), with Levy at the true current volatility as the benchmark. Knowing today's volatility was worth only about 6% for the average price option (against 28% for the vanilla), so there was little for the network to exploit. Zero-cost win: failed (network +0.013 worse). Beats calibrated band at 3 or more costs: failed (1 of 4; the network won only at 50bp, by 0.021). Unwind schedule: passed. The registered prediction for the zero-cost test ("uncertain") was too optimistic; an updated expectation stated before training, after a 6% preview, was that it would fail.
- Interpretation: the network adds value where the classical model is materially wrong, not where it is already nearly right. Its one robust advantage on this contract is at high cost (50bp), where it also pays less in costs. Best training epochs were 73-80 of 80, so the networks were still improving.
- Records: outputs/phase4/ (foundation gate runs and tests, preregistration.json, levy_band_scales.json, sweep, five networks and histories, training_summary_apo.csv, phase4_test_results.csv, phase4_test_bootstrap.csv, phase4_unwind_schedule.csv, gate_results.json, phase4_test_comparison.png) and outputs/phase4/heston_extension/ (preregistration.json, band scales, five networks and histories, extension test results, bootstrap, schedule, results.json, chart), plus outputs/results_log.csv.

Phase 5 - Limitations. Train at 30% vol, test at 50%. Gate (as specified): the degradation is documented and explained; operationalised before any network was evaluated at 50% as: measured (H1), located in the state space (H3, H4), attributed to a cause (H2, H5, H6), and every failed prediction explained. Individual predictions may fail without failing the gate.
Design (pre-registered and pushed before any network was evaluated at 50%, outputs/phase5/preregistration.json, including a disclosed benchmark-only preview): test paths are the Phase 2 test shocks (seed 44) scaled to 50% volatility, so only the volatility changes. Strategies: the Phase 2 networks unchanged (network_30); an oracle (delta, or Whalley-Wilmott band re-calibrated at 50% on validation paths, scale 0.375 at every cost); a stale desk (delta, or band, at 30% with the Phase 2 scales); the same network design retrained at 50% (network_50); and volatility-aware networks trained on per-path volatility uniform in 20-40% (range A, 50% outside) or 20-60% (range B, 50% inside), at 0 and 20bp. A state is "never seen" if its log-moneyness lies outside the minimum-maximum of the 100,000 Phase 2 training paths on that date.

Phase 5 result: gate PASSED; 6 of 7 predictions held.
- H1 degradation (pass): network_30 excess risk over the oracle +1.59 at zero cost (entropic risk 2.45 against 0.86), +1.56/+1.46/+1.41/+1.33 at 5/10/20/50bp; all intervals exclude zero. The stale desk's excess is +2.29 to +2.84.
- H3 regime error (pass): regressing (network - delta at 50%) on (delta at 30% - delta at 50%) over 1.29 million in-range test states gives slope 0.86 and R-squared 0.96. The network hedges like a 30% model; it cannot adapt because volatility is not one of its inputs.
- H2 same information (fail): the network avoided 30.7% of the stale desk's excess risk at zero cost (-0.70, 95% CI -0.89 to -0.50) against a predicted 5-30%. The mechanism matches: carrying 86% of the stale hedge error implies roughly 0.86^2 = 74% of its risk. The registered range was narrower than the measurement noise (the interval implies 22-39%). The pre-committed reading holds: an accident of the flattening learned at 30%, not adaptation. The gap widens with cost (-1.51 at 50bp); its mechanism is not established.
- H4 extrapolation (pass): on never-seen states (0.95% of test states, constant across dates because the blind spot is a fixed number of standard deviations: about 4.4 at 30%, which is about 2.6 at 50%), the network departs from its own world's answer (delta at 30%) 2.2 times as much as on comparable seen states. 53% of never-seen states received impossible hedges (outside 0-1 futures per option by more than 0.02) against 2.5% of seen states, yet substituting delta at 30% on those states changes entropic risk by only -0.009, under 1% of the damage.
- H5 recalibration (pass, 4 of 4): network_50 beats the oracle at every cost by 0.17-0.32 (zero cost -0.20), all significant. The Phase 2 advantage is a property of the method, not of the 30% world.
- H6 volatility as an input: range B (50% inside training) beats the oracle by 0.19-0.20 at 0 and 20bp, matching network_50 (H6a pass on the one-sided reading fixed before test scoring; the two-sided reading, within 0.05 either way, fails because it beats the oracle by more). Range A (50% outside training) ties the oracle (-0.015, 95% CI -0.13 to +0.07 at zero cost); ordering B < A < network_30 holds with all differences significant (H6b pass). Interior check on the 30% test set: range A slightly better than the Phase 2 benchmarks (-0.010, significant), range B tied: training across volatilities costs nothing in a normal market.
- Caveats: a GBM step change is not a realistic regime shift (no volatility of volatility, skew or jumps); network_30 without a volatility input is a worst case, since a desk always sees implied volatility; volatility-aware networks were given the true volatility, so estimation error is untested; extrapolation was tested one modest step only (40% to 50%); the networks' edge over true-volatility benchmarks is much larger at 50% than at 30%, partly because lambda = 1 was frozen for a 30% world and larger P&L swings make the entropic objective more tail-focused.
- Process notes: the test-scoring cell was run on a copy of the repository before the author ran it, to verify it executes; afterwards only the chart layout changed. The H6a reading was fixed after a training convergence check and before test scoring, and both readings are reported.
- Records: outputs/phase5/ (preregistration.json, config.json, oracle band scales and sweep, training_range_map.csv, exp1 results, bootstrap and verdict, exp1_where_it_fails.png, nine networks and histories, training_summary_phase5.csv, exp2_3_test_results.csv, gate_results.json, phase5_fixes.png) and outputs/results_log.csv.

Phase 6 - Write-up and charts (notebook 07_writeup). Gate (as specified): a 3-4 page write-up with a limitations section, and three charts: P&L distributions by strategy at a representative cost, the network's hedge against Black-76 delta showing the emergent band, and CVaR against cost with one curve per strategy.

Phase 6 result: COMPLETE.
- WRITEUP.md: the question, set-up, results by phase with frictions stated, a limitations section led by the Phase 5 regime-shift results, and a closing view of where a learned hedging policy earns a place on a desk.
- Charts (outputs/phase6/): chart1_pnl_distributions.png (20bp, with a log-scale left tail and CVaR 99% markers), chart2_hedge_vs_delta.png (5bp against 50bp at 20 days to expiry, coloured by yesterday's holding minus today's delta), chart3_cvar_vs_cost.png (CVaR 95% and 99%, recorded Phase 2 results). They are rebuilt from the Phase 2 test set and saved networks; before plotting, the notebook re-scores four strategies at 20bp and ties out to the recorded Phase 2 values to four decimals.
- Reading of chart 3: the network has the thinnest tail at every cost; its CVaR 99% lead over Leland is roughly constant (about 0.2), while its lead over the calibrated band and delta widens with cost. Leland has the thinner tail of the two classical cost-aware hedges on CVaR, the calibrated band on entropic risk.
- Limitation recorded at this stage: every network was trained once from one random initialisation, so the bootstrap intervals capture test-path noise but not variation from retraining.

## Reproducibility

- Every script and notebook sets fixed random seeds (NumPy and PyTorch), and the seed is recorded.
- Every experiment run writes a record (config.json or gate_results.json) next to its outputs in outputs/, recording parameters, seeds and library versions.
- Every result is also appended to outputs/results_log.csv, one row per run and strategy; re-running a notebook replaces its rows rather than duplicating them.
- Validation and test paths are generated with different seeds from training paths and are never used for training; the test set is not used for model selection.
- Gates from Phase 2 attempt 2 onwards are pre-registered and pushed to GitHub before training; from Phase 3 the training cells refuse to run until the pre-registration is in the pushed history.
- Notebooks 01 and 02 were restarted and run top to bottom before commit and reproduced exactly. Notebooks 03-06 contain long training runs and cells that write pre-registration records, so they are not re-run in full (doing so would overwrite pushed pre-registrations); their reproducibility rests on fixed seeds, self-contained cells that regenerate their own paths, and backward-compatibility checks (a saved Phase 2 network re-scored to its recorded value, 0.4916, after each shared-code change). Earlier versions of this README stated that every notebook was fully re-run before commit; that was corrected at the Phase 4 checkpoint.
- Notebook 07 regenerates everything it plots and ties out to the recorded Phase 2 values before drawing.
- Exact package versions are pinned in requirements.txt.

## Repository structure

- WRITEUP.md - the 3-4 page write-up with charts
- notebooks/ - one notebook per phase: 01_blackseventysix, 02_zero_cost_replication, 03_transaction_costs, 04_stochastic_vol, 05_average_price_options, 06_limitations, 07_writeup (Phase 6)
- src/pricing.py - Black-76 prices and Greeks; Heston closed-form price; Levy average price option price, delta and in-the-money probability
- src/simulate.py - path simulation (GBM and Heston), Monte Carlo pricing and implied volatility
- src/hedging.py - P&L accounting, the hedging network (level or trade output, optional extra state), average price option payoff and state, risk measures and the training loop
- src/benchmarks.py - delta, Whalley-Wilmott (with band scaling) and Leland hedges; Levy surfaces (with volatility per path and date) and band hedges for average price options; trading statistics
- src/results.py - the run log
- outputs/ - charts, saved models, each run's record, and results_log.csv

## Status

Complete. Phases 0, 1, 3 and 5 passed their gates; Phases 2 and 4 are recorded as partial against their gates (Phase 2: hysteresis emerged, a hard no-trade band did not; Phase 4: the roll-off was learned, no edge over the near-exact Levy benchmark). Phase 6 (write-up and charts) delivered.