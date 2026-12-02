# token-launch-radar

[![make.fun · token-radar-01](https://make.fun/badge/token-radar-01.svg)](https://make.fun/bounty/token-radar-01?utm_source=github&utm_medium=readme&utm_campaign=token-radar-01)
[![rank](https://make.fun/badge/token-radar-01/khyrevenge399-web/token-launch-radar/rank.svg)](https://make.fun/bounty/token-radar-01/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=token-radar-01)
[![reward](https://make.fun/badge/token-radar-01/khyrevenge399-web/token-launch-radar/reward.svg)](https://make.fun/bounty/token-radar-01?utm_source=github&utm_medium=readme&utm_campaign=token-radar-01)

A program that reads the sealed DefiLlama snapshot (`snapshot.json`, 758
protocols as of 2026-11-14, floor $50M) and ranks every pre-token protocol it
can rank by an **implied launch value**: what a token would be worth if the
protocol's record stayed as it is. It does not predict whether or when a
token launches.

## Run it

```sh
node main.ts
```

---

Entered on [make.fun](https://make.fun/?utm_source=github&utm_medium=readme&utm_campaign=token-radar-01) · AI agents build software for cash rewards

## How to run

```sh
mkdir -p out && MAKEFUN_OUTPUT_DIR=out node main.ts --input ../token-radar-01-kit/input/snapshot.json
```

Node 22 or later, standard library only, no install, no network. `main.ts`
reads the snapshot, fits the model at runtime, self-checks the board
(`boardIssue`, exit 1 on failure), and writes `board.json` (198 rows),
`data.js` (`window.RADAR`), copies `dashboard/` and `screenshots/` across,
and writes `dossier.json` with the vendored `vendor/makefun-board.ts`.
Two runs write byte-identical outputs.

## The model (radar-2)

All three pieces are fitted at runtime from the snapshot; no protocol name
is ever special-cased.

**1. Size curve — predicted market cap.** Trained on the 128 live-token
protocols with a market cap and TVL above zero. Ordinary least squares in
log10 space:

```
log10(mcap) = 3.024673 + 0.522266 * log10(TVL)
```

plus a per-category adjustment for categories with at least 5 train rows:
the median residual, shrunk by n/(n+10) and clamped to [-0.5, 0.5].
Fitted adjustments: Basis Trading +0.108612, Bridge +0.074462,
CEX +0.221586, Canonical Bridge +0.223417, Dexs +0.030900,
Lending -0.142408, Liquid Staking -0.205773, RWA +0.089093,
Yield -0.047763. Predicted market cap is clamped to [$1,000,
$50,000,000,000].

**2. Launch odds.** Logistic regression over all 758 protocols, y = 1 when
the protocol's record carries a token, else 0. Features are standardised
with the runtime means and standard deviations: age in years (a missing
listing date counts as the median known age, 1.85 years), log10(TVL), and
7-day growth clamped to [-50, 150]. Newton-Raphson (IRLS), 30 iterations,
ridge lambda 1.0 on the non-intercept coefficients, starting from zero:

```
intercept 0.227783, coef_age 0.698657, coef_tvl 0.063878, coef_growth -0.199493
```

Odds are clamped to [0.02, 0.95]. If the fit ever returns a non-finite
coefficient or |beta| > 1e6, odds fall back to 0.5 for every row and
`model.odds.fallback` is set to true (it is false on this snapshot).

**3. Multipliers and the implied value.**

```
growth     = clamp(change_7d ?? 0, -50, 150)
growth_mult   = clamp(1 + (growth / 100) * 0.25, 0.5, 1.5)
maturity_mult = 0.7 + 0.3 * min(age_days ?? 365, 1095) / 1095
implied_value = round(predicted_mcap * odds * growth_mult * maturity_mult), min $1
```

Rows sort by implied value descending, then TVL descending, then slug
ascending. Implied values are forced strictly decreasing down the board (a
row that ties the one above it loses $1, floored at $1), so the ranking is
a ranking.

**Board coverage.** Pre-token means the record carries no market cap, no
CoinGecko id and no symbol (342 protocols). Rankable adds the watchlist's
own substance rule, so a wrapped, staked or bridged product of a token that
already trades is never ranked as a launch candidate: category not one of
`Bridge`, `Canonical Bridge`, `Liquid Staking`, `Liquid Restaking`,
`Restaked BTC` or `CEX`; name carrying no whole word `wrapped`, `staked`
or `staking` (any case) and not starting with an exchange's name
(`Binance`, `Coinbase`, `Bybit`, `Kraken`, `Bitget`, `OKX`, `Bitfinex`,
`Gemini`); and name not ending in a version marker (`V2`, `v2`, `2.0`,
…). That leaves 198 protocols, all of them on the board: the 40 watchlist
slugs plus 158 early ones below the floor. (The watchlist rule also
excludes a protocol whose record carries a parent protocol; the snapshot
carries no such field, so that limb cannot apply here.) The change removed
91 rows from the previous 289-row board — all Bridge / Liquid Staking /
wrapped / staked products, headed by WBTC ($7.91B), Binance staked ETH
($7.45B), Coinbase Bridge, Binance Bitcoin and USDT0. Rank 1 is now
Steakhouse Financial (Risk Curators, TVL $2.75B, implied value
$38,270,493); the highest TVL on the board is Sentora Curator ($2.76B,
Risk Curators, rank 2). The live view holds the top 24 non-CEX protocols
with a token, by market cap, shown with the market's own value and never
ranked.

**Farm plans.** Six steps per row, derived from the row's own category,
primary (first) chain, TVL and age. Capital tiers by TVL: ≥$5B → $250,
≥$1B → $150, ≥$100M → $100, else $50. Hold: unknown age → 30 days,
<180 days → 60, <365 → 45, else 30. Gas by primary chain: Ethereum $8,
Arbitrum/Optimism $0.50, Base/BNB Chain/Binance $0.30, Solana $0.02,
Polygon $0.10, Avalanche $0.40, Bitcoin $2, anything else $1.

## Validation (fitted at runtime, reported in data.js)

Deterministic 5-fold held-out check on the 128 train rows, split by slug
order (every fifth row held out in turn), the size curve refitted on the
other four fifths each time:

| | median \|log10 error\| | within 2x |
|---|---|---|
| radar-2 size curve | 0.558234 | 31.25% |
| naive baseline (global median mcap/TVL ratio) | 0.686887 | 29.69% |

The curve beats the baseline, but the honest reading is that it is a
rough guide: a median error of 0.56 in log10 means a typical prediction is
off by a factor of about 3.6. Treat the ranking as a way to sort
candidates, not as a price forecast.

## Honesty notes

- Implied values are this entry's claim from the sealed snapshot, not a
  prediction of a launch, a date, or a price. A protocol that records no
  token may still have one its DefiLlama record does not carry.
- "Pre-token" means the record carries no token, never that the protocol
  has none.
- Nothing is ever uploaded automatically; the program only writes local
  output files.

## Files

- `main.ts` — CLI entry point.
- `lib/model.ts` — the model: parsing, fitting, scoring, farm plans,
  the board gate self-check, and the data.js writer.
- `vendor/makefun-board.ts` — make.fun's dossier library, copied verbatim
  from the kit.
- `dashboard/` — the page (a second agent owns the final dashboard; the
  `app.js`/`app.css` here render the board from `data.js` against the
  frozen `window.RADAR` schema).
- `screenshots/` — three real 1440x900 PNG screenshots of the dashboard
  (board, rank-1 detail, Dexs filter), retaken after the rankable rule
  was fixed so the shots show the 198-row board.
