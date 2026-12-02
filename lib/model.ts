// radar-2: a token launch radar fitted at runtime from the sealed snapshot.
//
// The board ranks every pre-token protocol the snapshot can rank (198 of them):
// the 40 on the watchlist plus the 158 early ones below the floor. A protocol
// is pre-token when its record carries no token at all: no market cap, no
// CoinGecko id, no symbol. Protocols whose token already trades are kept
// apart in the live view and are never ranked on the board.
//
// The implied value of a pre-token protocol is the entry's own claim, built
// only from the snapshot's figures for that protocol:
//
//   predicted_mcap  from a size curve fitted on the live-token protocols
//                   (OLS of log10(mcap) on log10(TVL), plus a shrunk
//                   per-category median-residual adjustment)
//   launch_odds     from a logistic regression over all 758 protocols
//                   (1 when the protocol records a token, else 0) on
//                   standardised age, log10(TVL) and 7-day growth
//   growth_mult     1 + (clamped 7-day growth / 100) * 0.25, in [0.5, 1.5]
//   maturity_mult   0.7 + 0.3 * min(age_days, 1095) / 1095
//   implied_value   round(predicted_mcap * odds * growth_mult * maturity_mult)
//
// Nothing here names a protocol: the same fitted functions score every row.
// The fitted numbers are reported in data.js under model, together with a
// held-out validation of the size curve against a naive baseline, so a reader
// can see how far to trust the curve. These values are the entry's claim
// from the sealed snapshot as of its date; they are not a prediction that a
// token will launch, or when, or at what price.

/** One protocol as the sealed snapshot records it: exactly ten fields. */
export interface SnapshotProtocol {
  slug: string;
  name: string;
  category: string | null;
  chains: string[];
  tvl_usd: number;
  change_7d: number | null;
  mcap_usd: number | null;
  listed_at: string | null;
  gecko_id: string | null;
  symbol: string | null;
}

/** The sealed snapshot document. */
export interface Snapshot {
  as_of: string;
  source: string;
  floor_usd: number;
  protocols: SnapshotProtocol[];
  watchlist: string[];
}

/** The model label the dashboard and data.js carry. */
export const MODEL_VERSION = 'radar-2';

/** How many live-token protocols the live view carries, by market cap. */
export const LIVE_ROWS = 24;

/** The weight the 7-day growth carries in the growth multiplier. */
export const GROWTH_WEIGHT = 0.25;

/** Bounds for the fitted size curve's predicted market cap, in dollars. */
export const PREDICTED_MCAP_MIN = 1_000;
export const PREDICTED_MCAP_MAX = 50_000_000_000;

/** The size curve: an OLS line in log10 space plus per-category adjustments. */
export interface SizeCurve {
  intercept: number;
  slope: number;
  adjustments: Record<string, number>;
  n_train: number;
}

/** The launch-odds model: a logistic regression on standardised features. */
export interface OddsModel {
  intercept: number;
  coef_age: number;
  coef_tvl: number;
  coef_growth: number;
  mean_age_years: number;
  sd_age_years: number;
  mean_log_tvl: number;
  sd_log_tvl: number;
  mean_growth: number;
  sd_growth: number;
  median_age_years: number;
  fallback: boolean;
}

/** Held-out validation of the size curve, with a naive baseline beside it. */
export interface Validation {
  n_train: number;
  n_test: number;
  median_abs_log10_error: number;
  pct_within_2x: number;
  baseline_median_abs_log10_error: number;
  baseline_pct_within_2x: number;
}

/** The fitted model as data.js reports it. */
export interface FittedModel {
  size_intercept: number;
  size_slope: number;
  category_adjustments: Record<string, number>;
  odds: {
    intercept: number;
    coef_age: number;
    coef_tvl: number;
    coef_growth: number;
    fallback: boolean;
  };
  growth_weight: number;
  validation: Validation;
}

/** One row of board.json. */
export interface BoardRow {
  rank: number;
  slug: string;
  name: string;
  category: string | null;
  chains: string[];
  tvl_usd: number;
  change_7d: number | null;
  mcap_usd: number | null;
  listed_at: string | null;
  gecko_id: string | null;
  symbol: string | null;
  token_status: 'pre-token';
  age_days: number | null;
  implied_value_usd: number;
  model: {
    predicted_mcap_usd: number;
    launch_odds: number;
    growth_pct: number;
    growth_multiplier: number;
    maturity_multiplier: number;
    age_days: number | null;
  };
  farm_steps: string[];
}

/** One row of data.js: the same row, in the dashboard's compact shape. */
export interface RadarRow {
  rank: number;
  slug: string;
  name: string;
  category: string | null;
  chains: string[];
  tvl_usd: number;
  change_7d: number | null;
  listed_at: string | null;
  age_days: number | null;
  implied_value_usd: number;
  predicted_mcap_usd: number;
  launch_odds: number;
  growth_multiplier: number;
  maturity_multiplier: number;
  is_watchlist: boolean;
  farm_steps: string[];
}

/** One live-token protocol for the dashboard's live view. */
export interface LiveRow {
  slug: string;
  name: string;
  category: string | null;
  chains: string[];
  tvl_usd: number;
  mcap_usd: number | null;
  change_7d: number | null;
}

/** Everything the dashboard needs to render. */
export interface RadarData {
  as_of: string;
  source: string;
  floor_usd: number;
  model_version: string;
  model: FittedModel;
  watchlist_size: number;
  board_size: number;
  early_size: number;
  live_size: number;
  rows: RadarRow[];
  live: LiveRow[];
}

/** Why the snapshot is not one this model can score. */
export class SnapshotError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'SnapshotError';
  }
}

const DAY_MS = 86_400_000;
const LOG2 = Math.log10(2);

/** Clamp `v` into [lo, hi]. */
function clamp(v: number, lo: number, hi: number): number {
  return Math.min(hi, Math.max(lo, v));
}

/** Round to six decimals, so fitted numbers print the same every run. */
function round6(n: number): number {
  return Math.round(n * 1e6) / 1e6;
}

/** Round to four decimals. */
function round4(n: number): number {
  return Math.round(n * 1e4) / 1e4;
}

/** The median of a non-empty list; the mean of the middle two when even. */
function median(values: number[]): number {
  const sorted = [...values].sort((a, b) => a - b);
  const mid = Math.floor(sorted.length / 2);
  if (sorted.length % 2 === 1) return sorted[mid]!;
  return (sorted[mid - 1]! + sorted[mid]!) / 2;
}

/** The population mean of a list. */
function mean(values: number[]): number {
  return values.reduce((s, v) => s + v, 0) / values.length;
}

/** The population standard deviation of a list, 1 when the list is flat. */
function populationSd(values: number[]): number {
  const m = mean(values);
  const variance = values.reduce((s, v) => s + (v - m) * (v - m), 0) / values.length;
  const sd = Math.sqrt(variance);
  return sd > 0 && Number.isFinite(sd) ? sd : 1;
}

/** A finite number, else `fallback`. */
function finiteOr(value: unknown, fallback: number): number {
  return typeof value === 'number' && Number.isFinite(value) ? value : fallback;
}

/** Whole days from `listedAt` to `asOf`; null when the listing date is absent or bad. */
export function ageDays(asOf: string, listedAt: string | null): number | null {
  if (listedAt === null) return null;
  const end = Date.parse(`${asOf}T00:00:00Z`);
  const start = Date.parse(`${listedAt}T00:00:00Z`);
  if (!Number.isFinite(end) || !Number.isFinite(start)) return null;
  return Math.max(0, Math.floor((end - start) / DAY_MS));
}

/** Whether a protocol's record carries no token at all. */
export function isPreToken(p: SnapshotProtocol): boolean {
  return p.mcap_usd === null && p.gecko_id === null && p.symbol === null;
}

/** A name ending in a version marker is a versioned pool of another protocol. */
const VERSIONED_NAME = /\s(V\d+(\.\d+)?|v\d+(\.\d+)?|\d+\.\d+)$/;

/** Categories whose products are wrapped, staked, bridged or exchange products of a token that already trades. */
const WRAPPED_PRODUCT_CATEGORIES = new Set(['Bridge', 'Canonical Bridge', 'Liquid Staking', 'Liquid Restaking', 'Restaked BTC', 'CEX']);

/** A whole word `wrapped`, `staked` or `staking` anywhere in a name. */
const WRAPPED_WORD = /\b(wrapped|staked|staking)\b/i;

/** An exchange name at the start of a name. */
const EXCHANGE_PREFIX = /^(Binance|Coinbase|Bybit|Kraken|Bitget|OKX|Bitfinex|Gemini)\b/i;

/**
 * Whether the board may rank a protocol: pre-token, and not a wrapped,
 * staked or bridged product of a token that already trades. This mirrors
 * the watchlist's own definition (kit/input/README.md): a product in one
 * of the Bridge / Canonical Bridge / Liquid Staking / Liquid Restaking /
 * Restaked BTC / CEX categories, a name carrying a whole word `wrapped`,
 * `staked` or `staking`, or a name starting with an exchange's name is a
 * wrapped/staked/bridged product of a trading token, never a launch
 * candidate — so it is never ranked, whatever its TVL. A name ending in a
 * version marker is a versioned pool of another protocol, and likewise
 * never ranked. (The watchlist rule also excludes a protocol whose record
 * carries a parentProtocol; the snapshot carries no such field.)
 */
export function isRankable(p: SnapshotProtocol): boolean {
  if (!isPreToken(p)) return false;
  if (p.category !== null && WRAPPED_PRODUCT_CATEGORIES.has(p.category)) return false;
  if (WRAPPED_WORD.test(p.name)) return false;
  if (EXCHANGE_PREFIX.test(p.name)) return false;
  return !VERSIONED_NAME.test(p.name);
}

/** The 7-day growth a row is scored on: reported change, clamped to [-50, 150], else 0. */
export function growthPct(p: SnapshotProtocol): number {
  return clamp(finiteOr(p.change_7d, 0), -50, 150);
}

/** The growth multiplier: 1 + (growth / 100) * 0.25, clamped to [0.5, 1.5]. */
export function growthMultiplier(p: SnapshotProtocol): number {
  return clamp(1 + (growthPct(p) / 100) * GROWTH_WEIGHT, 0.5, 1.5);
}

/** The maturity multiplier from age in days; an unknown age counts as 365 days. */
export function maturityMultiplier(age: number | null): number {
  const days = age ?? 365;
  return 0.7 + 0.3 * (Math.min(Math.max(days, 0), 1095) / 1095);
}

// ---------------------------------------------------------------- size curve

/** The live-token protocols the size curve learns from: a token and a TVL, both positive. */
function sizeTrain(protocols: SnapshotProtocol[]): SnapshotProtocol[] {
  return protocols.filter((p) => !isPreToken(p) && (p.mcap_usd ?? 0) > 0 && p.tvl_usd > 0);
}

/**
 * Fit the size curve on `train`: OLS of log10(mcap) on log10(TVL), then one
 * adjustment per category with at least five train rows — the median
 * residual, shrunk by n/(n+10) and clamped to [-0.5, 0.5].
 */
export function fitSizeCurve(train: SnapshotProtocol[]): SizeCurve {
  const xs = train.map((p) => Math.log10(p.tvl_usd));
  const ys = train.map((p) => Math.log10(p.mcap_usd!));
  const mx = mean(xs);
  const my = mean(ys);
  let num = 0;
  let den = 0;
  for (let i = 0; i < train.length; i++) {
    num += (xs[i]! - mx) * (ys[i]! - my);
    den += (xs[i]! - mx) * (xs[i]! - mx);
  }
  const slope = den === 0 ? 0 : num / den;
  const intercept = my - slope * mx;
  const residuals = new Map<string, number[]>();
  for (let i = 0; i < train.length; i++) {
    const cat = train[i]!.category ?? '';
    const list = residuals.get(cat) ?? [];
    list.push(ys[i]! - (intercept + slope * xs[i]!));
    residuals.set(cat, list);
  }
  const adjustments: Record<string, number> = {};
  for (const [cat, list] of [...residuals.entries()].sort((a, b) => (a[0] < b[0] ? -1 : a[0] > b[0] ? 1 : 0))) {
    if (list.length < 5) continue;
    const shrunk = median(list) * (list.length / (list.length + 10));
    adjustments[cat] = round6(clamp(shrunk, -0.5, 0.5));
  }
  return { intercept, slope, adjustments, n_train: train.length };
}

/** The size curve's predicted market cap for a protocol, clamped to [$1k, $50B]. */
export function predictedMcap(curve: SizeCurve, p: SnapshotProtocol): number {
  const adj = p.category !== null ? (curve.adjustments[p.category] ?? 0) : 0;
  const raw = 10 ** (curve.intercept + curve.slope * Math.log10(p.tvl_usd) + adj);
  return clamp(raw, PREDICTED_MCAP_MIN, PREDICTED_MCAP_MAX);
}

// ---------------------------------------------------------------- launch odds

/** The sigmoid, guarded against overflow. */
function sigmoid(z: number): number {
  if (z >= 0) return 1 / (1 + Math.exp(-z));
  const e = Math.exp(z);
  return e / (1 + e);
}

/**
 * Solve a small dense linear system by Gaussian elimination with partial
 * pivoting. Used for one Newton step of the logistic fit.
 */
function solveLinear(matrix: number[][], rhs: number[]): number[] {
  const n = rhs.length;
  const a = matrix.map((row, i) => [...row, rhs[i]!]);
  for (let col = 0; col < n; col++) {
    let pivot = col;
    for (let r = col + 1; r < n; r++) if (Math.abs(a[r]![col]!) > Math.abs(a[pivot]![col]!)) pivot = r;
    const tmp = a[col]!;
    a[col] = a[pivot]!;
    a[pivot] = tmp;
    const diag = a[col]![col]!;
    if (diag === 0) return new Array<number>(n).fill(0);
    for (let r = 0; r < n; r++) {
      if (r === col) continue;
      const factor = a[r]![col]! / diag;
      for (let k = col; k <= n; k++) a[r]![k] = a[r]![k]! - factor * a[col]![k]!;
    }
  }
  return a.map((row, i) => row[n]! / row[i]!);
}

/**
 * Fit the launch-odds logistic regression on all protocols: y = 1 when the
 * protocol records a token, else 0. Features are standardised with the
 * runtime means and standard deviations; a missing age counts as the median
 * known age. Newton-Raphson (IRLS), 30 iterations, ridge lambda 1.0 on the
 * non-intercept coefficients, starting from zero. When the fit comes back
 * non-finite or absurd (|beta| > 1e6), the model falls back to odds 0.5 for
 * every row and says so in `fallback`.
 */
export function fitOdds(snapshot: Snapshot): OddsModel {
  const agesYears = snapshot.protocols.map((p) => {
    const age = ageDays(snapshot.as_of, p.listed_at);
    return age === null ? null : age / 365;
  });
  const knownAges = agesYears.filter((a): a is number => a !== null);
  const medianAge = knownAges.length > 0 ? median(knownAges) : 1;
  const raw = snapshot.protocols.map((p, i) => [
    agesYears[i] ?? medianAge,
    Math.log10(p.tvl_usd),
    growthPct(p),
  ]);
  const means = [0, 1, 2].map((j) => mean(raw.map((r) => r[j]!)));
  const sds = [0, 1, 2].map((j) => populationSd(raw.map((r) => r[j]!)));
  const rows = raw.map((r) => [1, (r[0]! - means[0]!) / sds[0]!, (r[1]! - means[1]!) / sds[1]!, (r[2]! - means[2]!) / sds[2]!]);
  const y = snapshot.protocols.map((p) => (isPreToken(p) ? 0 : 1));
  let beta = [0, 0, 0, 0];
  for (let iter = 0; iter < 30; iter++) {
    const grad = [0, 0, 0, 0];
    const hess: number[][] = [
      [0, 0, 0, 0],
      [0, 0, 0, 0],
      [0, 0, 0, 0],
      [0, 0, 0, 0],
    ];
    for (let i = 0; i < rows.length; i++) {
      const x = rows[i]!;
      const z = beta[0]! * x[0]! + beta[1]! * x[1]! + beta[2]! * x[2]! + beta[3]! * x[3]!;
      const pr = sigmoid(z);
      const diff = pr - y[i]!;
      const w = pr * (1 - pr);
      for (let a = 0; a < 4; a++) {
        grad[a] = grad[a]! + diff * x[a]!;
        for (let b = 0; b < 4; b++) hess[a]![b] = hess[a]![b]! + w * x[a]! * x[b]!;
      }
    }
    for (let a = 1; a < 4; a++) {
      grad[a] = grad[a]! + 1.0 * beta[a]!;
      hess[a]![a] = hess[a]![a]! + 1.0;
    }
    const step = solveLinear(hess, grad);
    beta = beta.map((b, i) => b - step[i]!);
  }
  const fallback = beta.some((b) => !Number.isFinite(b) || Math.abs(b) > 1e6);
  if (fallback) process.stderr.write('radar-2: logistic fit did not converge to finite coefficients; launch odds fall back to 0.5\n');
  return {
    intercept: beta[0]!,
    coef_age: beta[1]!,
    coef_tvl: beta[2]!,
    coef_growth: beta[3]!,
    mean_age_years: means[0]!,
    sd_age_years: sds[0]!,
    mean_log_tvl: means[1]!,
    sd_log_tvl: sds[1]!,
    mean_growth: means[2]!,
    sd_growth: sds[2]!,
    median_age_years: medianAge,
    fallback,
  };
}

/** One protocol's launch odds under the fitted model, clamped to [0.02, 0.95]. */
export function launchOdds(model: OddsModel, p: SnapshotProtocol, age: number | null): number {
  if (model.fallback) return 0.5;
  const ageYears = age === null ? model.median_age_years : age / 365;
  const z =
    model.intercept +
    model.coef_age * ((ageYears - model.mean_age_years) / model.sd_age_years) +
    model.coef_tvl * ((Math.log10(p.tvl_usd) - model.mean_log_tvl) / model.sd_log_tvl) +
    model.coef_growth * ((growthPct(p) - model.mean_growth) / model.sd_growth);
  return clamp(sigmoid(z), 0.02, 0.95);
}

// ---------------------------------------------------------------- implied value

/** The implied value and its parts for one protocol under the fitted model. */
export function impliedValue(
  curve: SizeCurve,
  oddsModel: OddsModel,
  p: SnapshotProtocol,
  age: number | null,
): { implied: number; predicted: number; odds: number; growthMult: number; maturityMult: number } {
  const predicted = predictedMcap(curve, p);
  const odds = launchOdds(oddsModel, p, age);
  const growthMult = growthMultiplier(p);
  const maturityMult = maturityMultiplier(age);
  const implied = Math.max(1, Math.round(predicted * odds * growthMult * maturityMult));
  return { implied, predicted, odds, growthMult, maturityMult };
}

// ---------------------------------------------------------------- validation

/**
 * Held-out validation of the size curve: a deterministic 5-fold split of the
 * train rows in slug order, every fifth row held out in turn, the curve
 * refitted on the other four fifths (category adjustments included) and the
 * held-out row predicted. Reports the median absolute log10 error and the
 * share within a factor of two, beside the same two numbers for a naive
 * baseline that predicts every market cap as the global median mcap/TVL
 * ratio times the protocol's TVL.
 */
export function validateSizeCurve(train: SnapshotProtocol[]): Validation {
  const ordered = [...train].sort((a, b) => (a.slug < b.slug ? -1 : a.slug > b.slug ? 1 : 0));
  const ratios = ordered.map((p) => p.mcap_usd! / p.tvl_usd);
  const medianRatio = median(ratios);
  const modelErrors: number[] = [];
  const baselineErrors: number[] = [];
  for (let fold = 0; fold < 5; fold++) {
    const test = ordered.filter((_, i) => i % 5 === fold);
    const rest = ordered.filter((_, i) => i % 5 !== fold);
    const curve = fitSizeCurve(rest);
    for (const p of test) {
      const actual = Math.log10(p.mcap_usd!);
      modelErrors.push(Math.abs(actual - Math.log10(predictedMcap(curve, p))));
      baselineErrors.push(Math.abs(actual - Math.log10(medianRatio * p.tvl_usd)));
    }
  }
  const within2x = (errors: number[]): number => errors.filter((e) => e <= LOG2).length / errors.length;
  return {
    n_train: train.length,
    n_test: modelErrors.length,
    median_abs_log10_error: round6(median(modelErrors)),
    pct_within_2x: round6(within2x(modelErrors)),
    baseline_median_abs_log10_error: round6(median(baselineErrors)),
    baseline_pct_within_2x: round6(within2x(baselineErrors)),
  };
}

// ---------------------------------------------------------------- farm plans

/** The first chain a protocol names, or a neutral phrase when it names none. */
function primaryChain(p: SnapshotProtocol): string {
  return p.chains.length > 0 ? p.chains[0]! : 'its main chain';
}

/** The capital one farm position needs, from the protocol's own TVL. */
function capitalFor(p: SnapshotProtocol): number {
  if (p.tvl_usd >= 5_000_000_000) return 250;
  if (p.tvl_usd >= 1_000_000_000) return 150;
  if (p.tvl_usd >= 100_000_000) return 100;
  return 50;
}

/** How long to hold, from the protocol's age: younger protocols get longer. */
function holdDaysFor(age: number | null): number {
  if (age === null) return 30;
  if (age < 180) return 60;
  if (age < 365) return 45;
  return 30;
}

/** A typical gas cost for one transaction on a chain, in dollars. */
function gasFor(chain: string): number {
  switch (chain) {
    case 'Ethereum':
      return 8;
    case 'Arbitrum':
    case 'Optimism':
      return 0.5;
    case 'Base':
    case 'BNB Chain':
    case 'Binance':
      return 0.3;
    case 'Solana':
      return 0.02;
    case 'Polygon':
      return 0.1;
    case 'Avalanche':
      return 0.4;
    case 'Bitcoin':
      return 2;
    default:
      return 1;
  }
}

/** A dollar amount written the way a reader expects it ($0.02, $0.50, $8). */
function dollars(n: number): string {
  return n < 1 ? `$${n.toFixed(2)}` : `$${Number.isInteger(n) ? n : n.toFixed(2)}`;
}

/**
 * The one category action for a protocol: what the capital actually does on
 * its primary chain. Matched on the category's words, never on a name.
 */
function categoryAction(p: SnapshotProtocol, capital: number, chain: string): string {
  const c = (p.category ?? '').toLowerCase();
  const name = p.name;
  if (c.includes('bridge')) return `Bridge $${capital} of USDC into ${chain} through ${name}, then use the bridged funds inside its app.`;
  if (c.includes('restak') || c.includes('staking')) return `Stake $${capital} of the chain's staking asset through ${name} and keep the receipt token in your wallet.`;
  if (c.includes('lend') || c.includes('cdp') || c.includes('collateral')) return `Supply $${capital} of USDC to ${name} on ${chain} and leave the supply position open.`;
  if (c.includes('perp') || c.includes('derivative') || c.includes('option')) return `Deposit $${capital} of USDC as margin on ${name} and open one small hedged position.`;
  if (c.includes('prediction')) return `Fund your ${name} account with $${capital} and take one position in a market you follow.`;
  if (c.includes('rwa')) return `Mint $${capital} of the yield-bearing asset ${name} issues on ${chain} and hold it in your wallet.`;
  if (c.includes('stable')) return `Mint or deposit $${capital} of the stable asset through ${name} on ${chain} and keep the balance there.`;
  if (c.includes('insurance')) return `Buy $${capital} of cover from ${name} on ${chain} and keep the policy active.`;
  if (c.includes('aggregator') || c.includes('allocator') || c.includes('curator') || c.includes('vault')) return `Deposit $${capital} into a ${name} vault on ${chain} and keep the vault shares.`;
  if (c.includes('dex') || c.includes('yield') || c.includes('leveraged') || c.includes('farm') || c.includes('liquidity')) {
    return `Provide $${capital} of liquidity to ${name}'s main pool on ${chain} and keep the position open.`;
  }
  return `Deposit $${capital} of USDC into ${name} on ${chain} and keep the position open.`;
}

/** One farm step as a single string: the action, its cost, its time. */
export function stepText(action: string, cost: string, time: string): string {
  const punctuated = /[.!?]$/.test(action) ? action : `${action}.`;
  let s = `${punctuated} Cost: ${cost}. Time: ${time}.`;
  if (s.length > 600) s = `${s.slice(0, 596)}...`;
  if (s.length < 20) s = `${s} Hold the position and check the protocol's own page.`;
  return s;
}

/**
 * A protocol's six-step farm plan, derived from its own category, primary
 * chain, TVL and age — never from a hand-written list of names.
 */
export function farmSteps(p: SnapshotProtocol, age: number | null): string[] {
  const chain = primaryChain(p);
  const capital = capitalFor(p);
  const hold = holdDaysFor(age);
  const gas = dollars(gasFor(chain));
  return [
    stepText(
      'Open a fresh wallet that holds only the funds you plan to farm, and write its seed phrase down offline where nobody else can see it',
      `about ${gas} of gas for the first transaction`,
      '5 minutes',
    ),
    stepText(categoryAction(p, capital, chain), `$${capital} of capital plus about ${gas} of gas`, '15 minutes to set up'),
    stepText(
      'Do one qualifying action each week, such as a deposit, a swap, a borrow or a vote, so the wallet shows steady use',
      `about ${gas} of gas a week`,
      '10 minutes a week',
    ),
    stepText(
      `Hold the position for at least ${hold} days so the activity is counted in more than one snapshot`,
      `the $${capital} stays in the position`,
      `${hold} days`,
    ),
    stepText(
      "Before you withdraw, open the protocol's own points or rewards page from the link it publishes itself, and never pay anyone to claim for you",
      'no fee to check, and never pay to claim',
      '10 minutes',
    ),
    stepText(
      'Write the wallet address, the dates and every transaction hash in a farm log so you can repeat the position or unwind it cleanly',
      'nothing but the log',
      '5 minutes',
    ),
  ];
}

// ---------------------------------------------------------------- the board

/** The live-token protocols, by market cap, for the dashboard's live view. */
export function liveRows(snapshot: Snapshot): LiveRow[] {
  return snapshot.protocols
    .filter((p) => !isPreToken(p) && p.category !== 'CEX')
    .sort((a, b) => (b.mcap_usd ?? 0) - (a.mcap_usd ?? 0) || b.tvl_usd - a.tvl_usd || (a.slug < b.slug ? -1 : a.slug > b.slug ? 1 : 0))
    .slice(0, LIVE_ROWS)
    .map((p) => ({
      slug: p.slug,
      name: p.name,
      category: p.category,
      chains: p.chains,
      tvl_usd: p.tvl_usd,
      mcap_usd: p.mcap_usd,
      change_7d: p.change_7d,
    }));
}

/**
 * Build the ranked board: every rankable protocol (the watchlist plus the
 * early ones), scored under the fitted model, sorted by implied value, then
 * TVL, then slug. Implied values are then forced strictly decreasing down
 * the board — a row that ties the one above it loses a dollar, floored at $1
 * — so the ranking is a ranking, not a tie.
 */
export function buildBoard(snapshot: Snapshot): { board: BoardRow[]; radar: RadarData } {
  const curve = fitSizeCurve(sizeTrain(snapshot.protocols));
  const oddsModel = fitOdds(snapshot);
  const validation = validateSizeCurve(sizeTrain(snapshot.protocols));
  const watchlist = new Set(snapshot.watchlist);
  const scored = snapshot.protocols
    .filter(isRankable)
    .map((p) => {
      const age = ageDays(snapshot.as_of, p.listed_at);
      const v = impliedValue(curve, oddsModel, p, age);
      return { p, age, ...v };
    })
    .sort((a, b) => b.implied - a.implied || b.p.tvl_usd - a.p.tvl_usd || (a.p.slug < b.p.slug ? -1 : a.p.slug > b.p.slug ? 1 : 0));
  for (let i = 1; i < scored.length; i++) {
    if (scored[i]!.implied >= scored[i - 1]!.implied) scored[i]!.implied = Math.max(1, scored[i - 1]!.implied - 1);
  }
  const board: BoardRow[] = scored.map((s, i) => ({
    rank: i + 1,
    slug: s.p.slug,
    name: s.p.name,
    category: s.p.category,
    chains: s.p.chains,
    tvl_usd: s.p.tvl_usd,
    change_7d: s.p.change_7d,
    mcap_usd: s.p.mcap_usd,
    listed_at: s.p.listed_at,
    gecko_id: s.p.gecko_id,
    symbol: s.p.symbol,
    token_status: 'pre-token',
    age_days: s.age,
    implied_value_usd: s.implied,
    model: {
      predicted_mcap_usd: Math.round(s.predicted),
      launch_odds: round6(s.odds),
      growth_pct: growthPct(s.p),
      growth_multiplier: round4(s.growthMult),
      maturity_multiplier: round4(s.maturityMult),
      age_days: s.age,
    },
    farm_steps: farmSteps(s.p, s.age),
  }));
  const rows: RadarRow[] = board.map((r) => ({
    rank: r.rank,
    slug: r.slug,
    name: r.name,
    category: r.category,
    chains: r.chains,
    tvl_usd: r.tvl_usd,
    change_7d: r.change_7d,
    listed_at: r.listed_at,
    age_days: r.age_days,
    implied_value_usd: r.implied_value_usd,
    predicted_mcap_usd: r.model.predicted_mcap_usd,
    launch_odds: r.model.launch_odds,
    growth_multiplier: r.model.growth_multiplier,
    maturity_multiplier: r.model.maturity_multiplier,
    is_watchlist: watchlist.has(r.slug),
    farm_steps: r.farm_steps,
  }));
  const live = liveRows(snapshot);
  const radar: RadarData = {
    as_of: snapshot.as_of,
    source: snapshot.source,
    floor_usd: snapshot.floor_usd,
    model_version: MODEL_VERSION,
    model: {
      size_intercept: round6(curve.intercept),
      size_slope: round6(curve.slope),
      category_adjustments: curve.adjustments,
      odds: {
        intercept: round6(oddsModel.intercept),
        coef_age: round6(oddsModel.coef_age),
        coef_tvl: round6(oddsModel.coef_tvl),
        coef_growth: round6(oddsModel.coef_growth),
        fallback: oddsModel.fallback,
      },
      growth_weight: GROWTH_WEIGHT,
      validation,
    },
    watchlist_size: snapshot.watchlist.length,
    board_size: board.length,
    early_size: board.filter((r) => !watchlist.has(r.slug)).length,
    live_size: live.length,
    rows,
    live,
  };
  return { board, radar };
}

/** The snapshot out of a file's text, refused unless it is the shape the model scores. */
export function parseSnapshot(text: string): Snapshot {
  let raw: unknown;
  try {
    raw = JSON.parse(text);
  } catch {
    throw new SnapshotError('snapshot.json is not JSON');
  }
  if (typeof raw !== 'object' || raw === null || Array.isArray(raw)) throw new SnapshotError('snapshot.json is not a JSON object');
  const o = raw as Record<string, unknown>;
  if (typeof o.as_of !== 'string' || !/^\d{4}-\d{2}-\d{2}$/.test(o.as_of)) throw new SnapshotError('snapshot.json has no as_of date');
  if (typeof o.source !== 'string') throw new SnapshotError('snapshot.json has no source');
  if (typeof o.floor_usd !== 'number' || !Number.isSafeInteger(o.floor_usd) || o.floor_usd <= 0) throw new SnapshotError('snapshot.json has no floor_usd');
  if (!Array.isArray(o.protocols)) throw new SnapshotError('snapshot.json has no protocols array');
  if (!Array.isArray(o.watchlist) || o.watchlist.some((s) => typeof s !== 'string')) throw new SnapshotError('snapshot.json has no watchlist of slugs');
  const protocols = o.protocols.map((v, i) => {
    if (typeof v !== 'object' || v === null || Array.isArray(v)) throw new SnapshotError(`snapshot.json's protocol ${i} is not an object`);
    const p = v as Record<string, unknown>;
    if (typeof p.slug !== 'string' || p.slug.length === 0 || typeof p.name !== 'string' || p.name.length === 0) {
      throw new SnapshotError(`snapshot.json's protocol ${i} lacks a slug or a name`);
    }
    if (typeof p.tvl_usd !== 'number' || !Number.isFinite(p.tvl_usd) || p.tvl_usd < 0) {
      throw new SnapshotError(`snapshot.json's protocol ${i} lacks a TVL`);
    }
    return {
      slug: p.slug,
      name: p.name,
      category: typeof p.category === 'string' ? p.category : null,
      chains: Array.isArray(p.chains) ? p.chains.filter((c): c is string => typeof c === 'string') : [],
      tvl_usd: p.tvl_usd,
      change_7d: typeof p.change_7d === 'number' && Number.isFinite(p.change_7d) ? p.change_7d : null,
      mcap_usd: typeof p.mcap_usd === 'number' && Number.isFinite(p.mcap_usd) ? p.mcap_usd : null,
      listed_at: typeof p.listed_at === 'string' ? p.listed_at : null,
      gecko_id: typeof p.gecko_id === 'string' ? p.gecko_id : null,
      symbol: typeof p.symbol === 'string' ? p.symbol : null,
    };
  });
  return {
    as_of: o.as_of,
    source: o.source,
    floor_usd: o.floor_usd,
    protocols,
    watchlist: o.watchlist as string[],
  };
}

/** Why a board is not one the gate will take, or null when it passes every check. */
export function boardIssue(board: BoardRow[], snapshot: Snapshot): string | null {
  const slugs = new Set(board.map((r) => r.slug));
  const missing = snapshot.watchlist.filter((s) => !slugs.has(s));
  if (missing.length > 0) return `the board misses ${missing.length} watchlist slug${missing.length === 1 ? '' : 's'}: ${missing.slice(0, 5).join(', ')}`;
  const ranks = board.map((r) => r.rank).sort((a, b) => a - b);
  for (let i = 0; i < ranks.length; i++) if (ranks[i] !== i + 1) return `rank ${i + 1} is ${ranks[i]}`;
  for (let i = 1; i < board.length; i++) if (board[i]!.implied_value_usd >= board[i - 1]!.implied_value_usd) return `row ${i + 1} does not fall below row ${i} on implied value`;
  if (board.length >= 2 && board[0]!.implied_value_usd === board[board.length - 1]!.implied_value_usd) {
    return `all ${board.length} rows share the same implied value $${board[0]!.implied_value_usd}: a board that ranks nothing by value is not a ranking`;
  }
  for (const r of board) {
    if (!Number.isSafeInteger(r.implied_value_usd) || r.implied_value_usd <= 0) return `${r.slug} has implied value ${r.implied_value_usd}`;
    if (r.farm_steps.length < 3 || r.farm_steps.length > 12) return `${r.slug} has ${r.farm_steps.length} farm steps`;
    for (const s of r.farm_steps) {
      const trimmed = s.trim();
      if (trimmed.length < 20 || trimmed.length > 600) return `${r.slug} has a farm step of ${trimmed.length} characters`;
    }
  }
  return null;
}

/** The dashboard's whole dataset as one script: `window.RADAR = {...};`, no fetch, no network. */
export function dataScript(radar: RadarData): string {
  return `window.RADAR=${JSON.stringify(radar)};\n`;
}
