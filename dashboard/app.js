/* TOKEN RADAR — dashboard logic. Classic script, no network, no modules.
 * Data comes only from window.RADAR, loaded by data.js before this file.
 *
 * MODEL (also stated in the Model section of index.html):
 *   implied_value_usd = predicted_mcap_usd * launch_odds
 *                       * growth_multiplier * maturity_multiplier
 *   log10(predicted_mcap_usd) = model.size_intercept
 *       + model.size_slope * log10(tvl_usd)
 *       + model.category_adjustments[category]
 *   (a shrunk per-category median-residual adjustment; the predicted
 *   market cap is clamped to [$1k, $50B])
 *   launch_odds = sigmoid(model.odds.intercept
 *       + model.odds.coef_age   * z_age
 *       + model.odds.coef_tvl   * z_log_tvl
 *       + model.odds.coef_growth * z_growth)
 *   where each z is a STANDARDISED feature, (value - runtime mean) /
 *   runtime standard deviation: age in years, log10(tvl_usd), and
 *   7-day growth in percent clamped to [-50, 150]. The odds are then
 *   clamped to [0.02, 0.95]. The means and standard deviations live
 *   only in the model fit, so this page never recomputes the odds; it
 *   shows the precomputed launch_odds from data.js.
 *   growth_multiplier = clamp(1 + (clamp(change_7d, -50, 150) / 100)
 *       * model.growth_weight, 0.5, 1.5)   [growth_weight = 0.25]
 *   maturity_multiplier = 0.7 + 0.3 * min(age_days ?? 365, 1095) / 1095
 * The size curve was fitted on 128 live-token comparables and the odds
 * model on the same snapshot. The multipliers shown on this page are the
 * precomputed values from data.js; this page never re-fits anything.
 *
 * Conventions: change_7d is in PER CENT (12.5 = +12.5%, -10.5 = -10.5%).
 * pct fields in the validation block are fractions when <= 1, whole
 * percents otherwise; both are displayed with two decimals so the shown
 * numbers match the stored values exactly.
 */
(function () {
  "use strict";

  var DATA = (typeof window !== "undefined" && window.RADAR) || null;

  /* ---------------- formatting ---------------- */

  function esc(s) {
    return String(s == null ? "" : s).replace(/[&<>"']/g, function (c) {
      return { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c];
    });
  }

  function formatUSD(n) {
    if (n == null || !isFinite(n)) return "—";
    var a = Math.abs(n), sign = n < 0 ? "-" : "";
    if (a >= 1e9) return sign + "$" + (a / 1e9).toFixed(2) + "B";
    if (a >= 1e6) return sign + "$" + (a / 1e6).toFixed(1) + "M";
    if (a >= 1e3) return sign + "$" + (a / 1e3).toFixed(1) + "K";
    return sign + "$" + Math.round(a);
  }

  function formatPct(x) {
    if (x == null || !isFinite(x)) return "—";
    /* change_7d is stored in PER CENT in data.js (12.5 = +12.5%),
       so it is displayed as-is, not multiplied by 100. */
    return (x > 0 ? "+" : "") + x.toFixed(1) + "%";
  }

  function formatOdds(p) {
    if (p == null || !isFinite(p)) return "—";
    return (p * 100).toFixed(1) + "%";
  }

  function formatMult(m) {
    if (m == null || !isFinite(m)) return "—";
    return m.toFixed(2) + "×";
  }

  function formatAge(d) {
    if (d == null || !isFinite(d)) return "—";
    return Math.round(d) + " d";
  }

  function formatDate(iso) {
    if (iso == null || iso === "") return "—";
    return String(iso).slice(0, 10);
  }

  function formatPctField(v) {
    if (v == null || !isFinite(v)) return "—";
    /* Two decimals so the shown value matches the stored one exactly
       (0.3125 -> 31.25%, 0.296875 -> 29.69%), not a whole-percent rounding. */
    return (v <= 1 ? v * 100 : v).toFixed(2) + "%";
  }

  function formatNum(v, digits) {
    if (v == null || !isFinite(v)) return "—";
    return Number(v).toFixed(digits == null ? 2 : digits);
  }

  /* ---------------- state ---------------- */

  var state = {
    q: "",
    category: "",
    chain: "",
    watchlist: false,
    minTvl: 0,
    sortKey: "rank",
    sortDir: 1
  };

  var SORT_LABELS = {
    rank: "Rank",
    tvl_usd: "TVL",
    change_7d: "7d",
    age_days: "Age",
    implied_value_usd: "Implied value"
  };

  /* ---------------- element refs (filled in init) ---------------- */

  var el = {};

  function $(id) { return document.getElementById(id); }

  /* ---------------- filtering + sorting ---------------- */

  function applyFilters(rows) {
    var q = state.q.toLowerCase();
    return rows.filter(function (r) {
      if (state.watchlist && !r.is_watchlist) return false;
      if (state.category && r.category !== state.category) return false;
      if (state.chain && (!r.chains || r.chains.indexOf(state.chain) < 0)) return false;
      if (state.minTvl > 0 && !(r.tvl_usd >= state.minTvl)) return false;
      if (q) {
        var hay = ((r.name || "") + " " + (r.slug || "")).toLowerCase();
        if (hay.indexOf(q) < 0) return false;
      }
      return true;
    });
  }

  function sortRows(rows, key, dir) {
    var copy = rows.slice();
    copy.sort(function (a, b) {
      var av = a[key], bv = b[key];
      if (av == null && bv == null) return 0;
      if (av == null) return 1;   /* missing values always sort last */
      if (bv == null) return -1;
      if (av < bv) return -1 * dir;
      if (av > bv) return 1 * dir;
      return 0;
    });
    return copy;
  }

  /* ---------------- board ---------------- */

  function rowHtml(r) {
    var change = r.change_7d;
    var changeCls = change == null ? "" : (change > 0 ? "pos" : change < 0 ? "neg" : "");
    var watch = r.is_watchlist ? '<span class="badge">Watchlist</span>' : "";
    return '<tr data-slug="' + esc(r.slug) + '" tabindex="0">' +
      '<td class="num">' + esc(r.rank) + "</td>" +
      "<td><strong>" + esc(r.name) + "</strong> " +
        '<span class="slug">' + esc(r.slug) + "</span>" + watch + "</td>" +
      "<td>" + esc(r.category || "—") + "</td>" +
      "<td>" + esc((r.chains || []).join(", ")) + "</td>" +
      '<td class="num">' + formatUSD(r.tvl_usd) + "</td>" +
      '<td class="num ' + changeCls + '">' + formatPct(change) + "</td>" +
      '<td class="num">' + formatAge(r.age_days) + "</td>" +
      '<td class="num strong">' + formatUSD(r.implied_value_usd) + "</td>" +
      "</tr>";
  }

  function renderBoard() {
    var rows = DATA.rows || [];
    var visible = sortRows(applyFilters(rows), state.sortKey, state.sortDir);
    el.boardBody.innerHTML = visible.map(rowHtml).join("");
    el.rowCount.textContent = "Showing " + visible.length + " of " + rows.length;
    el.boardEmpty.hidden = visible.length > 0;
    updateSortButtons();
  }

  function updateSortButtons() {
    var buttons = document.querySelectorAll("#board thead th[data-sort] button");
    for (var i = 0; i < buttons.length; i++) {
      var b = buttons[i];
      var key = b.getAttribute("data-sort");
      var active = key === state.sortKey;
      b.textContent = SORT_LABELS[key] + (active ? (state.sortDir === 1 ? " ▲" : " ▼") : "");
      if (active) b.classList.add("sorted"); else b.classList.remove("sorted");
      b.parentNode.setAttribute("aria-sort", active ? (state.sortDir === 1 ? "ascending" : "descending") : "none");
    }
  }

  function setSort(key) {
    if (state.sortKey === key) {
      state.sortDir = -state.sortDir;
    } else {
      state.sortKey = key;
      state.sortDir = key === "rank" ? 1 : -1; /* values sort high-first */
    }
    renderBoard();
  }

  /* ---------------- detail ---------------- */

  function renderDetail(slug) {
    var rows = DATA.rows || [];
    var r = null;
    for (var i = 0; i < rows.length; i++) {
      if (rows[i].slug === slug) { r = rows[i]; break; }
    }
    if (!r) {
      el.detailBody.innerHTML = "<h2 id=\"detail-title\" tabindex=\"-1\">Not found</h2>" +
        "<p>No protocol with slug <strong>" + esc(slug) + "</strong> is on the board.</p>";
      return;
    }
    var watch = r.is_watchlist ? '<span class="badge">Watchlist</span>' : "";
    var steps = r.farm_steps || [];
    var stepsHtml = steps.length
      ? "<ol class=\"steps\">" + steps.map(function (s) { return "<li>" + esc(s) + "</li>"; }).join("") + "</ol>"
      : "<p>No farm steps recorded for this protocol.</p>";
    el.detailBody.innerHTML =
      "<h2 id=\"detail-title\" tabindex=\"-1\">" + esc(r.name) + " <span class=\"slug\">#" + esc(r.rank) +
        " · " + esc(r.slug) + "</span>" + watch + "</h2>" +
      "<table class=\"kv\"><tbody>" +
      kv("Category", esc(r.category || "—")) +
      kv("Chains", esc((r.chains || []).join(", "))) +
      kv("TVL", formatUSD(r.tvl_usd)) +
      kv("7-day TVL change", formatPct(r.change_7d)) +
      kv("Listed", formatDate(r.listed_at)) +
      kv("Age", formatAge(r.age_days)) +
      kv("Implied launch value", "<strong>" + formatUSD(r.implied_value_usd) + "</strong>") +
      "</tbody></table>" +
      "<h3>Model breakdown</h3>" +
      "<p class=\"hint\">implied = predicted market cap × launch odds × growth × maturity</p>" +
      "<table class=\"kv\"><tbody>" +
      kv("Predicted market cap", formatUSD(r.predicted_mcap_usd)) +
      kv("Launch odds", formatOdds(r.launch_odds)) +
      kv("Growth multiplier", formatMult(r.growth_multiplier)) +
      kv("Maturity multiplier", formatMult(r.maturity_multiplier)) +
      kv("Implied launch value", "<strong>" + formatUSD(r.implied_value_usd) + "</strong>") +
      "</tbody></table>" +
      "<h3>How to farm it</h3>" + stepsHtml;
    document.title = r.name + " — Token Radar";
  }

  function kv(label, valueHtml) {
    return "<tr><th scope=\"row\">" + label + "</th><td>" + valueHtml + "</td></tr>";
  }

  /* ---------------- live (already trading) ---------------- */

  function renderLive() {
    var live = DATA.live || [];
    el.liveBody.innerHTML = live.map(function (r) {
      var ratio = (r.mcap_usd != null && r.tvl_usd) ? (r.mcap_usd / r.tvl_usd).toFixed(2) + "×" : "—";
      var change = r.change_7d;
      var changeCls = change == null ? "" : (change > 0 ? "pos" : change < 0 ? "neg" : "");
      return "<tr>" +
        "<td><strong>" + esc(r.name) + "</strong> " + '<span class="slug">' + esc(r.slug) + "</span></td>" +
        "<td>" + esc(r.category || "—") + "</td>" +
        "<td>" + esc((r.chains || []).join(", ")) + "</td>" +
        '<td class="num">' + formatUSD(r.tvl_usd) + "</td>" +
        '<td class="num">' + formatUSD(r.mcap_usd) + "</td>" +
        '<td class="num">' + ratio + "</td>" +
        '<td class="num ' + changeCls + '">' + formatPct(change) + "</td>" +
        "</tr>";
    }).join("");
  }

  /* ---------------- model + header ---------------- */

  function renderModel() {
    var m = DATA.model || {};
    var v = m.validation || {};
    el.modelVer.textContent = DATA.model_version || "radar-2";
    el.modelVer2.textContent = DATA.model_version || "radar-2";
    el.sizeIntercept.textContent = formatNum(m.size_intercept, 3);
    el.sizeSlope.textContent = formatNum(m.size_slope, 3);
    el.snapshotLine.textContent =
      "Snapshot as of " + (DATA.as_of || "—") +
      " · Source: " + (DATA.source || "sealed snapshot") +
      " · 758 protocols scanned" +
      " · " + (DATA.watchlist_size != null ? DATA.watchlist_size : 40) + " watchlist" +
      " · " + (DATA.board_size != null ? DATA.board_size : (DATA.rows || []).length) + " board rows" +
      " · " + (DATA.early_size != null ? DATA.early_size : 0) + " early finds" +
      " · " + (DATA.live_size != null ? DATA.live_size : (DATA.live || []).length) + " already trading";
    el.validationLine.innerHTML =
      "Held-out validation (test n=" + esc(v.n_test) + ", train n=" + esc(v.n_train) + "): " +
      "median |log10 error| <strong>" + formatNum(v.median_abs_log10_error, 3) + "</strong>" +
      " · <strong>" + formatPctField(v.pct_within_2x) + "</strong> within 2× of the actual market cap" +
      " · naive baseline: median error " + formatNum(v.baseline_median_abs_log10_error, 3) +
      ", " + formatPctField(v.baseline_pct_within_2x) + " within 2×.";
  }

  /* ---------------- filters ---------------- */

  function populateSelect(selectEl, values) {
    var seen = {}, unique = [];
    values.forEach(function (v) { if (v && !seen[v]) { seen[v] = true; unique.push(v); } });
    unique.sort();
    selectEl.innerHTML = '<option value="">All</option>' +
      unique.map(function (v) { return '<option value="' + esc(v) + '">' + esc(v) + "</option>"; }).join("");
  }

  function populateFilters() {
    var rows = DATA.rows || [];
    var cats = [], chains = [];
    rows.forEach(function (r) {
      if (r.category) cats.push(r.category);
      (r.chains || []).forEach(function (c) { chains.push(c); });
    });
    populateSelect(el.cat, cats);
    populateSelect(el.chain, chains);
  }

  function readControlsIntoState() {
    state.q = el.q.value.trim();
    state.category = el.cat.value;
    state.chain = el.chain.value;
    state.watchlist = el.watchlist.checked;
    state.minTvl = parseFloat(el.minTvl.value) || 0;
  }

  function syncControls() {
    el.q.value = state.q;
    el.cat.value = state.category;
    el.chain.value = state.chain;
    el.watchlist.checked = state.watchlist;
    el.minTvl.value = state.minTvl > 0 ? String(state.minTvl) : "";
  }

  function resetFilters() {
    state.q = "";
    state.category = "";
    state.chain = "";
    state.watchlist = false;
    state.minTvl = 0;
    syncControls();
    renderBoard();
    updateHashFromState();
  }

  /* ---------------- hash routing ---------------- */

  function parseQuery(qs) {
    var params = {};
    if (!qs) return params;
    qs.split("&").forEach(function (pair) {
      var eq = pair.indexOf("=");
      if (eq < 0) return;
      var k = decodeURIComponent(pair.slice(0, eq).replace(/\+/g, " "));
      var v = decodeURIComponent(pair.slice(eq + 1).replace(/\+/g, " "));
      params[k] = v;
    });
    return params;
  }

  function parseHash() {
    var h = (location.hash || "").replace(/^#/, "");
    if (h.indexOf("/detail/") === 0) {
      var slug = h.slice("/detail/".length);
      try { slug = decodeURIComponent(slug); } catch (e) { /* keep raw slug */ }
      return { view: "detail", slug: slug };
    }
    var qmark = h.indexOf("?");
    var params = qmark >= 0 ? parseQuery(h.slice(qmark + 1)) : {};
    return { view: "board", params: params };
  }

  function applyParamsToState(params) {
    if (params.category != null) state.category = params.category;
    if (params.chain != null) state.chain = params.chain;
    if (params.q != null) state.q = params.q;
    if (params.watchlist != null) state.watchlist = params.watchlist === "1" || params.watchlist === "true";
    var mt = params.min_tvl != null ? params.min_tvl : params.minTvl;
    if (mt != null) state.minTvl = parseFloat(mt) || 0;
  }

  function updateHashFromState() {
    var parts = [];
    if (state.q) parts.push("q=" + encodeURIComponent(state.q));
    if (state.category) parts.push("category=" + encodeURIComponent(state.category));
    if (state.chain) parts.push("chain=" + encodeURIComponent(state.chain));
    if (state.watchlist) parts.push("watchlist=1");
    if (state.minTvl > 0) parts.push("min_tvl=" + encodeURIComponent(String(state.minTvl)));
    var h = "#/" + (parts.length ? "?" + parts.join("&") : "");
    if (location.hash !== h && history.replaceState) {
      history.replaceState(null, "", h);
    }
  }

  function showBoardView() {
    el.model.hidden = false;
    el.controls.hidden = false;
    el.boardSection.hidden = false;
    el.liveSection.hidden = false;
    el.detailSection.hidden = true;
    document.title = "Token Radar — Pre-token protocols ranked by implied launch value";
  }

  function showDetailView() {
    el.model.hidden = true;
    el.controls.hidden = true;
    el.boardSection.hidden = true;
    el.liveSection.hidden = true;
    el.detailSection.hidden = false;
  }

  function route() {
    var parsed = parseHash();
    if (parsed.view === "detail") {
      showDetailView();
      renderDetail(parsed.slug);
      window.scrollTo(0, 0);
      /* Move keyboard focus to the detail heading so keyboard and
         screen-reader users land on the new view, not the old one. */
      var heading = el.detailBody.querySelector("#detail-title");
      if (heading && heading.focus) heading.focus();
    } else {
      applyParamsToState(parsed.params);
      syncControls();
      showBoardView();
      renderBoard();
    }
  }

  /* ---------------- init ---------------- */

  function init() {
    el.modelVer = $("model-ver");
    el.modelVer2 = $("model-ver-2");
    el.sizeIntercept = $("size-intercept");
    el.sizeSlope = $("size-slope");
    el.snapshotLine = $("snapshot-line");
    el.validationLine = $("validation-line");
    el.q = $("q");
    el.cat = $("cat");
    el.chain = $("chain");
    el.watchlist = $("watchlist");
    el.minTvl = $("min-tvl");
    el.reset = $("reset");
    el.rowCount = $("row-count");
    el.boardBody = $("board-body");
    el.boardEmpty = $("board-empty");
    el.model = $("model");
    el.controls = $("controls");
    el.boardSection = $("board-section");
    el.detailSection = $("detail-section");
    el.liveSection = $("live-section");
    el.detailBody = $("detail-body");
    el.liveBody = $("live-body");

    if (!DATA || !DATA.rows) {
      el.snapshotLine.textContent = "data.js did not load — no window.RADAR found.";
      el.boardEmpty.hidden = false;
      el.boardEmpty.textContent = "Data not loaded. Check that data.js sits beside the dashboard folder.";
      return;
    }

    populateFilters();
    renderModel();
    renderLive();

    el.q.addEventListener("input", function () { readControlsIntoState(); renderBoard(); updateHashFromState(); });
    el.minTvl.addEventListener("input", function () { readControlsIntoState(); renderBoard(); updateHashFromState(); });
    el.cat.addEventListener("change", function () { readControlsIntoState(); renderBoard(); updateHashFromState(); });
    el.chain.addEventListener("change", function () { readControlsIntoState(); renderBoard(); updateHashFromState(); });
    el.watchlist.addEventListener("change", function () { readControlsIntoState(); renderBoard(); updateHashFromState(); });
    el.reset.addEventListener("click", resetFilters);

    var sortButtons = document.querySelectorAll("#board thead th[data-sort] button");
    for (var i = 0; i < sortButtons.length; i++) {
      (function (btn) {
        btn.addEventListener("click", function () { setSort(btn.getAttribute("data-sort")); });
      })(sortButtons[i]);
    }

    el.boardBody.addEventListener("click", function (ev) {
      var tr = ev.target.closest ? ev.target.closest("tr[data-slug]") : null;
      if (tr) location.hash = "#/detail/" + encodeURIComponent(tr.getAttribute("data-slug"));
    });
    el.boardBody.addEventListener("keydown", function (ev) {
      if (ev.key !== "Enter" && ev.key !== " ") return;
      var tr = ev.target.closest ? ev.target.closest("tr[data-slug]") : null;
      if (tr) {
        ev.preventDefault();
        location.hash = "#/detail/" + encodeURIComponent(tr.getAttribute("data-slug"));
      }
    });

    window.addEventListener("hashchange", route);
    route();
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init);
  } else {
    init();
  }
})();
