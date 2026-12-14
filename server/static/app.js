/* NewsSim dashboard: plain JavaScript + Plotly, no build step. */
"use strict";

// ------------------------------------------------------------------ constants
const C = {
  cos: "#257de0", cosPale: "#84b9f3", jac: "#f47230", jacPale: "#f6a67c",
  ink: "#1b3350", ink2: "#51637a", ink3: "#8193a8", grid: "#e7ecf1", axis: "#c3ceda", gray: "#a9b5c3",
};
// Category identity: validated all-pairs (light) with the dataviz validator; symbols are the secondary encoding.
const CAT = {
  business: { color: "#6a4ce2", symbol: "circle" },
  entertainment: { color: "#00b894", symbol: "square" },
  politics: { color: "#ec4647", symbol: "diamond" },
  sport: { color: "#008a17", symbol: "triangle-up" },
  tech: { color: "#f2a600", symbol: "cross" },
};
const LABEL = {
  jaccard: "Jaccard (word sets)", cosine: "Cosine (TF-IDF)", cosine_sublinear: "Cosine (log-TF-IDF)",
  cosine_tf: "Cosine (raw TF)", ochiai: "Ochiai (binary cosine)", weighted_jaccard: "Weighted Jaccard",
  shingle_jaccard: "Jaccard (2-shingles)", minhash: "MinHash Jaccard",
};
// Each measure belongs to a family: the set view (orange) or the vector view (blue).
const STYLE = {
  cosine: { color: C.cos, dash: "solid", width: 2.5 },
  jaccard: { color: C.jac, dash: "solid", width: 2.5 },
  cosine_sublinear: { color: C.cosPale, dash: "dash", width: 2 },
  weighted_jaccard: { color: C.jacPale, dash: "dash", width: 2 },
  cosine_tf: { color: C.gray, dash: "dot", width: 1.5 },
  ochiai: { color: C.gray, dash: "dashdot", width: 1.5 },
  shingle_jaccard: { color: C.gray, dash: "longdash", width: 1.5 },
  minhash: { color: C.gray, dash: "dot", width: 1.5 },
};
const SAMPLES = {
  short: "Manchester United won an important football match after scoring three goals against Liverpool. The team played very well and fans celebrated the victory.",
  tech: "Apple unveils a faster iPod and a new online music download service as competition with Microsoft and Sony heats up in the digital music market.",
};

// ------------------------------------------------------------------ helpers
const $ = (sel, root = document) => root.querySelector(sel);
const $$ = (sel, root = document) => [...root.querySelectorAll(sel)];
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const fmt = (x, d = 3) => (x == null || Number.isNaN(x) ? "–" : Number(x).toFixed(d));
const pct = (x, d = 1) => (x == null ? "–" : (100 * x).toFixed(d) + "%");
const num = (x) => Number(x).toLocaleString("en-US");
const catDot = (c) => `<span class="cat"><i style="background:${CAT[c]?.color || C.gray}"></i>${esc(c)}</span>`;

async function api(path, body) {
  const res = await fetch(path, body ? { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) } : {});
  if (!res.ok) {
    let msg = `Request failed (${res.status})`;
    try { const j = await res.json(); msg = typeof j.detail === "string" ? j.detail : msg; } catch (_) { /* keep default */ }
    throw new Error(msg);
  }
  return res.json();
}
function toast(msg) {
  const t = $("#toast"); t.textContent = msg; t.classList.add("show");
  clearTimeout(toast._t); toast._t = setTimeout(() => t.classList.remove("show"), 3200);
}

// Plotly defaults: recessive grid, system font, hover on every mark.
function layout(extra = {}) {
  const axis = { gridcolor: C.grid, linecolor: C.axis, zeroline: false, tickfont: { color: C.ink2, size: 11 }, title: { font: { color: C.ink2, size: 12 } }, automargin: true };
  return {
    font: { family: getComputedStyle(document.body).fontFamily, size: 12, color: C.ink },
    paper_bgcolor: "rgba(0,0,0,0)", plot_bgcolor: "rgba(0,0,0,0)",
    margin: { l: 52, r: 16, t: 10, b: 44 },
    hoverlabel: { bgcolor: "#fff", bordercolor: C.axis, font: { color: C.ink, size: 12 } },
    legend: { orientation: "h", y: -0.2, x: 0, font: { size: 11, color: C.ink2 } },
    ...extra,
    xaxis: { ...axis, ...(extra.xaxis || {}) },
    yaxis: { ...axis, ...(extra.yaxis || {}) },
  };
}
const CONFIG = { displayModeBar: false, responsive: true };
const plot = (id, data, lay) => Plotly.react(id, data, layout(lay), CONFIG);

// ------------------------------------------------------------------ router
const loaded = {};
function route() {
  const page = (location.hash.replace("#/", "") || "search").split("?")[0];
  const valid = ["search", "compare", "evaluation", "map", "dataset", "method"];
  const p = valid.includes(page) ? page : "search";
  $$(".page").forEach((s) => (s.hidden = s.id !== `page-${p}`));
  $$(".rail a[data-page]").forEach((a) => a.classList.toggle("active", a.dataset.page === p));
  if (!loaded[p] && PAGES[p]) { loaded[p] = true; PAGES[p](); }
  // Plotly needs a resize when a hidden page becomes visible
  requestAnimationFrame(() => $$(`#page-${p} .js-plotly-plot`).forEach((g) => Plotly.Plots.resize(g)));
  if (p === "search") drawSpine();
  deepLink(p);
}

// Shareable links: #/search?q=some+text  and  #/compare?a=11&b=614
function deepLink(p) {
  const qs = new URLSearchParams(location.hash.split("?")[1] || "");
  if (p === "search" && qs.get("q")) { $("#query").value = qs.get("q"); state.excludeDoc = null; runSearch(); }
  if (p === "compare" && qs.get("a") && qs.get("b")) preloadCompare({ doc_id: +qs.get("a") }, { doc_id: +qs.get("b") });
}
window.addEventListener("hashchange", route);

// ================================================================== SEARCH
const state = { excludeDoc: null, last: null };

function initSearch() {
  $("#search-form").addEventListener("submit", (e) => { e.preventDefault(); runSearch(); });
  $("#query").addEventListener("input", () => (state.excludeDoc = null));
  $("#samples").addEventListener("click", async (e) => {
    const b = e.target.closest("button"); if (!b) return;
    if (b.dataset.sample) { $("#query").value = SAMPLES[b.dataset.sample]; state.excludeDoc = null; runSearch(); }
    if (b.dataset.random) {
      const a = await api("/api/random"); $("#query").value = a.text; state.excludeDoc = a.doc_id;
      runSearch(`Article #${a.doc_id} (${a.category}) used as the query; it is left out of its own results.`);
    }
  });
  window.addEventListener("resize", () => drawSpine());
}

async function runSearch(note) {
  const text = $("#query").value.trim();
  if (!text) { $("#query").focus(); toast("Paste some text first."); return; }
  const btn = $("#search-form .btn.primary"); btn.disabled = true; btn.textContent = "Comparing…";
  try {
    const r = await api("/api/search", { text, top_k: +$("#topk").value, exclude_doc: state.excludeDoc });
    state.last = r; renderSearch(r, note);
  } catch (err) { toast(err.message); }
  finally { btn.disabled = false; btn.textContent = "Compare similarity"; }
}

function renderSearch(r, note) {
  $("#search-out").hidden = false; $("#search-empty").hidden = true;
  const k = r.results.cosine.results.length, ag = r.agreement;
  const pc = r.results.cosine.predicted_category, pj = r.results.jaccard.predicted_category;
  $("#agree-strip").innerHTML = `
    <div><div class="v">${ag.overlap} of ${k}</div><div class="l">articles found by both measures</div></div>
    <div><div class="v">${fmt(ag.spearman_all_docs, 2)}</div><div class="l">rank correlation over all ${num(2126)} articles (Spearman)</div></div>
    <div><div class="v">${catDot(pc)}</div><div class="l">category by cosine top-${k} vote</div></div>
    <div><div class="v">${catDot(pj)}</div><div class="l">category by Jaccard top-${k} vote</div></div>`;

  const both = new Set(r.results.cosine.results.map((x) => x.doc_id).filter((id) => r.results.jaccard.results.some((y) => y.doc_id === id)));
  for (const m of ["cosine", "jaccard"]) {
    const rows = r.results[m].results, top = rows[0]?.score || 1, otherName = m === "cosine" ? "Jaccard" : "cosine";
    $(`#res-${m}`).innerHTML = rows.map((x) => `
      <li class="res ${both.has(x.doc_id) ? "shared" : ""}" data-doc="${x.doc_id}" tabindex="0">
        <div class="res-top"><span class="rank">${x.rank}</span><span class="res-title">${esc(x.title)}</span></div>
        <div class="res-meta">${catDot(x.category)}
          <span class="bar" title="relative to the best score"><span style="width:${(100 * x.score / top).toFixed(1)}%"></span></span>
          <span class="score">${fmt(x.score)}</span>
          <span class="other">${otherName} #${x.other_rank} · ${fmt(x.other_score)}</span></div>
        <div class="res-why">
          <h4>${x.n_shared} shared of ${x.n_union} distinct words (Jaccard = ${x.n_shared}/${x.n_union})</h4>
          <div class="terms">${x.shared_terms.map((t) => `<span>${esc(t)}</span>`).join("")}</div>
          ${x.cosine_terms.length ? `<h4>Words carrying the cosine score</h4><div class="contrib">${x.cosine_terms.map((t) =>
            `<span>${esc(t.term)}</span><span><span class="b" style="display:block;width:${(100 * t.share).toFixed(1)}%"></span></span><span>${pct(t.share, 0)}</span>`).join("")}</div>` : ""}
          <div class="res-actions"><button type="button" data-open="${x.doc_id}">Read article</button><button type="button" data-cmp="${x.doc_id}">Compare with my text</button></div>
        </div>
      </li>`).join("");
  }
  $$(".results").forEach((ol) => (ol.onclick = onResultClick));
  $$(".results").forEach((ol) => (ol.onkeydown = (e) => { if (e.key === "Enter") onResultClick(e); }));
  $$(".res").forEach((li) => {
    li.onmouseenter = () => $$(`.res[data-doc="${li.dataset.doc}"]`).forEach((x) => x.classList.add("hl"));
    li.onmouseleave = () => $$(".res.hl").forEach((x) => x.classList.remove("hl"));
  });
  requestAnimationFrame(drawSpine);

  // distributions: two small multiples, each on its own scale
  const d = r.distributions, mids = (e) => e.slice(0, -1).map((v, i) => (v + e[i + 1]) / 2);
  plot("chart-dist", [
    { type: "bar", x: mids(d.cosine.edges), y: d.cosine.counts, marker: { color: C.cos }, name: "Cosine", hovertemplate: "cosine ≈ %{x:.3f}<br>%{y} articles<extra></extra>" },
    { type: "bar", x: mids(d.jaccard.edges), y: d.jaccard.counts, marker: { color: C.jac }, name: "Jaccard", xaxis: "x2", yaxis: "y2", hovertemplate: "Jaccard ≈ %{x:.3f}<br>%{y} articles<extra></extra>" },
  ], {
    grid: { rows: 1, columns: 2, pattern: "independent" }, bargap: 0.08, showlegend: false,
    yaxis: { type: "log", title: { text: "articles (log)" } }, yaxis2: { type: "log", gridcolor: C.grid, tickfont: { color: C.ink2, size: 11 } },
    xaxis: { title: { text: "cosine score" } }, xaxis2: { title: { text: "Jaccard score", font: { color: C.ink2, size: 12 } }, gridcolor: C.grid, tickfont: { color: C.ink2, size: 11 } },
  });
  const cats = Object.keys(r.per_category_mean.cosine);
  plot("chart-percat", ["cosine", "jaccard"].map((m) => ({
    type: "bar", name: m === "cosine" ? "Cosine" : "Jaccard", x: cats, y: cats.map((c) => r.per_category_mean[m][c]),
    marker: { color: m === "cosine" ? C.cos : C.jac }, hovertemplate: `%{x}: %{y:.4f}<extra>${m}</extra>`,
  })), { barmode: "group", bargap: 0.3, bargroupgap: 0.08, yaxis: { title: { text: "mean score" } }, legend: { orientation: "h", y: 1.12, x: 0 } });
  const q = r.query;
  $("#query-meta").innerHTML = `${note ? esc(note) + " " : ""}Your text: ${q.n_words} words → ${q.n_tokens} tokens after cleaning, ${q.n_terms} distinct.` +
    (q.n_oov ? ` ${q.n_oov} never appear in the corpus (${q.out_of_vocabulary.slice(0, 6).map(esc).join(", ")}${q.n_oov > 6 ? "…" : ""}); they still enlarge Jaccard's union.` : "") +
    ` Answered in ${fmt(r.elapsed_ms, 0)} ms.`;
}

function onResultClick(e) {
  const open = e.target.closest("[data-open]"), cmp = e.target.closest("[data-cmp]");
  if (open) { openArticle(+open.dataset.open); return; }
  if (cmp) { preloadCompare({ text: $("#query").value }, { doc_id: +cmp.dataset.cmp }); return; }
  const li = e.target.closest(".res"); if (!li) return;
  li.classList.toggle("open"); requestAnimationFrame(drawSpine);
}

// The spine: one line per article found by both measures, from its cosine rank to its Jaccard rank.
function drawSpine() {
  const svg = $("#spine"), duel = $(".duel");
  if (!svg || !duel || $("#search-out").hidden || getComputedStyle(svg).display === "none") return;
  const box = duel.getBoundingClientRect();
  svg.setAttribute("height", box.height); svg.setAttribute("viewBox", `0 0 72 ${box.height}`);
  const y = (li) => { const r = li.getBoundingClientRect(); return Math.min(r.top - box.top + 20, r.top - box.top + r.height / 2); };
  let paths = "";
  $$("#res-cosine .res.shared").forEach((a) => {
    const b = $(`#res-jaccard .res[data-doc="${a.dataset.doc}"]`); if (!b) return;
    const y1 = y(a), y2 = y(b);
    paths += `<path d="M0 ${y1} C 36 ${y1}, 36 ${y2}, 72 ${y2}" fill="none" stroke="${C.ink}" stroke-width="1.5" stroke-opacity=".55"/>`;
  });
  svg.innerHTML = paths;
}

// ================================================================== DRAWER
async function openArticle(id) {
  const d = $("#drawer"), body = $("#drawer-body");
  body.innerHTML = `<p class="muted">Loading article #${id}…</p>`;
  d.classList.add("open"); d.setAttribute("aria-hidden", "false");
  try {
    const a = await api(`/api/article/${id}`);
    const nb = (m) => a.neighbours[m].map((n) => `<li data-id="${n.doc_id}">${esc(n.title)} <span class="muted">${fmt(n.score)}</span></li>`).join("");
    body.innerHTML = `
      <div class="muted">Article #${a.doc_id} · ${catDot(a.category)} · ${a.n_words} words, ${a.n_terms} distinct terms</div>
      <h2>${esc(a.title)}</h2>
      <div class="actions"><button class="btn primary" data-act="query">Find similar articles</button><button class="btn" data-act="cmp">Compare with another article</button></div>
      <div class="nb"><div><h3 class="t-c">Nearest by cosine</h3><ol>${nb("cosine")}</ol></div><div><h3 class="t-j">Nearest by Jaccard</h3><ol>${nb("jaccard")}</ol></div></div>
      <div class="body-text">${esc(a.text)}</div>`;
    body.onclick = (e) => {
      const li = e.target.closest("li[data-id]"); if (li) { openArticle(+li.dataset.id); return; }
      const act = e.target.closest("[data-act]")?.dataset.act;
      if (act === "query") { closeDrawer(); location.hash = "#/search"; $("#query").value = a.text; state.excludeDoc = a.doc_id; runSearch(`Article #${a.doc_id} used as the query; it is left out of its own results.`); }
      if (act === "cmp") { closeDrawer(); preloadCompare({ doc_id: a.doc_id }, null); }
    };
  } catch (err) { body.innerHTML = `<p>${esc(err.message)}</p>`; }
}
function closeDrawer() { const d = $("#drawer"); d.classList.remove("open"); d.setAttribute("aria-hidden", "true"); }
document.addEventListener("keydown", (e) => { if (e.key === "Escape") closeDrawer(); });

// ================================================================== COMPARE
const pair = { a: null, b: null };   // {doc_id, category} when an article is chosen

function initCompare() {
  for (const side of ["a", "b"]) {
    const root = $(`.pair-side[data-side="${side}"]`), ta = $("textarea", root), idIn = $(".doc-id", root);
    root.addEventListener("click", async (e) => {
      const pick = e.target.closest("[data-pick]")?.dataset.pick; if (!pick) return;
      const cat = pick === "same" ? pair.a?.category : null;
      if (pick === "same" && !cat) { toast("Choose an article for A first."); return; }
      const a = await api(`/api/random${cat ? `?category=${cat}` : ""}`);
      setSide(side, a);
    });
    idIn.addEventListener("change", async () => {
      if (idIn.value === "") return;
      try { setSide(side, await api(`/api/article/${+idIn.value}`)); } catch (err) { toast(err.message); }
    });
    ta.addEventListener("input", () => { pair[side] = null; $(".pair-meta", root).textContent = "Your own text"; idIn.value = ""; });
  }
  $("#compare-form").addEventListener("submit", (e) => { e.preventDefault(); runCompare(); });
}
function setSide(side, a) {
  const root = $(`.pair-side[data-side="${side}"]`);
  pair[side] = { doc_id: a.doc_id, category: a.category };
  $("textarea", root).value = a.text; $(".doc-id", root).value = a.doc_id;
  $(".pair-meta", root).innerHTML = `Article #${a.doc_id} · ${catDot(a.category)}`;
}
async function preloadCompare(a, b) {
  location.hash = "#/compare";
  if (!loaded.compare) { loaded.compare = true; initCompare(); }
  const fill = async (side, ref) => {
    if (!ref) return;
    if (ref.doc_id != null) setSide(side, await api(`/api/article/${ref.doc_id}`));
    else { const root = $(`.pair-side[data-side="${side}"]`); $("textarea", root).value = ref.text; pair[side] = null; $(".pair-meta", root).textContent = "Your own text"; }
  };
  await fill("a", a); await fill("b", b);
  if (a && b) runCompare();
}
async function runCompare() {
  const ref = (side) => {
    const root = $(`.pair-side[data-side="${side}"]`);
    return pair[side] ? { doc_id: pair[side].doc_id } : { text: $("textarea", root).value.trim() };
  };
  const A = ref("a"), B = ref("b");
  if ((A.text === "" ) || (B.text === "")) { toast("Fill in both documents."); return; }
  try { renderCompare(await api("/api/compare", { a: A, b: B })); } catch (err) { toast(err.message); }
}
function renderCompare(r) {
  $("#compare-out").hidden = false;
  const order = ["cosine", "cosine_sublinear", "cosine_tf", "ochiai", "jaccard", "weighted_jaccard", "shingle_jaccard", "minhash"];
  const ys = order.map((m) => LABEL[m]);
  plot("chart-measures", [{
    type: "bar", orientation: "h", y: ys, x: order.map((m) => r.scores[m]),
    marker: { color: order.map((m) => STYLE[m].color) }, text: order.map((m) => fmt(r.scores[m])), textposition: "outside", cliponaxis: false,
    hovertemplate: "%{y}: %{x:.4f}<extra></extra>",
  }], { yaxis: { autorange: "reversed" }, xaxis: { range: [0, Math.max(...order.map((m) => r.scores[m])) * 1.18 || 1], title: { text: "similarity" } }, margin: { l: 160, r: 20, t: 6, b: 40 } });

  // Venn: circle areas ∝ set sizes, overlap area ∝ shared words (solved numerically)
  const s = r.sets, na = s.only_a + s.shared, nb = s.only_b + s.shared;
  const R = (n) => Math.sqrt(n / Math.PI);
  const ra = R(na), rb = R(nb), overlapArea = (d) => {
    if (d >= ra + rb) return 0; if (d <= Math.abs(ra - rb)) return Math.PI * Math.min(ra, rb) ** 2;
    const a1 = ra * ra * Math.acos((d * d + ra * ra - rb * rb) / (2 * d * ra)), a2 = rb * rb * Math.acos((d * d + rb * rb - ra * ra) / (2 * d * rb));
    return a1 + a2 - 0.5 * Math.sqrt((-d + ra + rb) * (d + ra - rb) * (d - ra + rb) * (d + ra + rb));
  };
  let lo = Math.abs(ra - rb), hi = ra + rb;
  for (let i = 0; i < 60; i++) { const mid = (lo + hi) / 2; overlapArea(mid) > s.shared ? (lo = mid) : (hi = mid); }
  const dist = (lo + hi) / 2, scale = 120 / Math.max(ra, rb), W = 460, H = 300, cx = W / 2 - (dist * scale) / 2;
  $("#venn").innerHTML = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="A has ${na} distinct words, B has ${nb}, ${s.shared} shared">
    <circle cx="${cx}" cy="140" r="${ra * scale}" fill="${C.cos}" fill-opacity=".14" stroke="${C.ink}" stroke-width="1.5"/>
    <circle cx="${cx + dist * scale}" cy="140" r="${rb * scale}" fill="${C.jac}" fill-opacity=".14" stroke="${C.ink}" stroke-width="1.5"/>
    <text x="${cx - ra * scale * 0.45}" y="146" text-anchor="middle" font-size="20" font-weight="650" fill="${C.ink}">${s.only_a}</text>
    <text x="${cx + dist * scale / 2 + (ra - rb) * scale * 0.05}" y="146" text-anchor="middle" font-size="20" font-weight="700" fill="${C.ink}">${s.shared}</text>
    <text x="${cx + dist * scale + rb * scale * 0.45}" y="146" text-anchor="middle" font-size="20" font-weight="650" fill="${C.ink}">${s.only_b}</text>
    <text x="${W / 2}" y="${H - 12}" text-anchor="middle" font-size="13" fill="${C.ink2}">J = ${s.shared} / ${s.union} = ${fmt(r.scores.jaccard)}  ·  highest possible for these lengths: ${fmt(s.jaccard_upper_bound)}</text>
  </svg>`;

  const cc = r.cosine_contributions;
  if (cc.length) {
    const tot = cc.reduce((t, x) => t + x.value, 0) || 1;
    plot("chart-contrib", [{ type: "bar", orientation: "h", y: cc.map((x) => x.term), x: cc.map((x) => x.value), marker: { color: C.cos },
      customdata: cc.map((x) => x.value / tot), hovertemplate: "%{y}: %{x:.4f} (%{customdata:.0%} of shown)<extra></extra>" }],
      { yaxis: { autorange: "reversed" }, xaxis: { title: { text: "tfidf(A) × tfidf(B)" } }, margin: { l: 110, r: 16, t: 6, b: 40 } });
  } else { Plotly.purge("chart-contrib"); $("#chart-contrib").innerHTML = '<p class="muted">No shared words, so cosine is 0.</p>'; }
  const list = (arr) => arr.length ? `<div class="terms">${arr.map((t) => `<span>${esc(t)}</span>`).join("")}</div>` : '<p class="muted">none</p>';
  $("#term-lists").innerHTML = `<div class="term-cols"><div><h4>Only in A</h4>${list(s.only_a_terms)}</div><div><h4>Shared (${s.shared})</h4>${list(s.shared_terms)}</div><div><h4>Only in B</h4>${list(s.only_b_terms)}</div></div>`;
}

// ================================================================== EVALUATION
async function initEvaluation() {
  let e;
  try { e = await api("/api/evaluation"); } catch (_) { $("#eval-missing").hidden = false; $("#eval-body").hidden = true; return; }
  const M = e.measures, cmp = e.comparison, con = e.consistency;
  const ALL = ["cosine", "cosine_sublinear", "cosine_tf", "ochiai", "jaccard", "weighted_jaccard", "shingle_jaccard", "minhash"].filter((m) => M[m]);

  // --- verdicts
  const qi = con.lengths.indexOf(5), di = con.noise_levels.indexOf(0.3);
  const pt = cmp.paired_test_p10;
  $("#verdicts").style.gridTemplateColumns = "repeat(auto-fit, minmax(220px, 1fr))";
  $("#verdicts").innerHTML = [
    ["j", "Full articles", `${pct(M.jaccard.precision_at_k["10"])} vs ${pct(M.cosine.precision_at_k["10"])}`,
      `Precision@10 of Jaccard vs cosine when a whole article is the query (Wilcoxon p ${pt.p_value < 0.001 ? "< 0.001" : "= " + fmt(pt.p_value)}). MAP is a tie: ${fmt(M.jaccard.map)} vs ${fmt(M.cosine.map)}.`],
    ["c", "Short queries", `${pct(con.query_length_p5.cosine[qi])} vs ${pct(con.query_length_p5.jaccard[qi])}`,
      "Precision@5 of cosine vs Jaccard with a 5-word query. IDF weighting matters most when there are few words."],
    ["c", "Consistency under noise", `${pct(con.deletion.top10_stability.cosine[di], 0)} vs ${pct(con.deletion.top10_stability.jaccard[di], 0)}`,
      "Share of the top-10 that survives deleting 30% of the query's words: cosine vs Jaccard."],
    ["b", "Agreement", `${pct(cmp.topk_overlap["10"], 0)}`,
      `Average overlap of the two top-10 lists. Scores correlate (Spearman ${fmt(cmp.correlation.spearman, 2)}) but rankings at the top often differ.`],
  ].map(([w, who, n, p]) => `<div class="verdict"><div class="who">${w === "b" ? "" : `<i class="sw ${w}"></i>`}${who}</div><div class="num">${n}</div><p>${p}</p></div>`).join("");

  // --- P@k curves
  const ks = [...Array(50).keys()].map((i) => i + 1);
  plot("ev-pk", ALL.map((m) => ({ type: "scatter", mode: "lines", name: LABEL[m], x: ks, y: M[m].precision_curve,
    line: { color: STYLE[m].color, dash: STYLE[m].dash, width: STYLE[m].width }, hovertemplate: `${LABEL[m]}<br>P@%{x} = %{y:.3f}<extra></extra>` })),
    { xaxis: { title: { text: "k (number of results)" } }, yaxis: { title: { text: "precision" }, tickformat: ".0%" }, hovermode: "x unified", legend: { orientation: "h", y: -0.28 } });

  // --- ablation: MAP with CI (a dot plot: the axis does not start at zero)
  const byMap = [...ALL].sort((a, b) => M[a].map - M[b].map);
  plot("ev-ablation", [{ type: "scatter", mode: "markers", y: byMap.map((m) => LABEL[m]), x: byMap.map((m) => M[m].map),
    marker: { color: byMap.map((m) => STYLE[m].color), size: 13, line: { color: "#fff", width: 1.5 } },
    error_x: { type: "data", symmetric: false, array: byMap.map((m) => M[m].map_ci[1] - M[m].map), arrayminus: byMap.map((m) => M[m].map - M[m].map_ci[0]), color: C.ink2, thickness: 1.2, width: 4 },
    hovertemplate: "%{y}<br>MAP %{x:.3f}<extra></extra>" }],
    { xaxis: { title: { text: "mean average precision" }, range: [0.3, 0.65] }, margin: { l: 160, r: 30, t: 6, b: 44 } });

  // --- table
  const cols = [["P@1", (m) => M[m].precision_at_k["1"]], ["P@10", (m) => M[m].precision_at_k["10"]], ["MAP", (m) => M[m].map],
    ["MRR", (m) => M[m].mrr], ["nDCG@10", (m) => M[m].ndcg_at_10], ["10-NN accuracy", (m) => M[m].knn_accuracy],
    ["ROC-AUC", (m) => M[m].separation.auc], ["Cohen's d", (m) => M[m].separation.cohens_d]];
  const best = cols.map(([, f]) => Math.max(...ALL.map(f)));
  $("#ev-table").innerHTML = `<thead><tr><th>Measure</th>${cols.map(([h]) => `<th>${h}</th>`).join("")}<th>ms / query</th><th>Mean score</th></tr></thead><tbody>` +
    ALL.map((m) => `<tr class="${m === "cosine" || m === "jaccard" ? "main" : ""}"><td><i class="sw" style="background:${STYLE[m].color};margin-right:8px"></i>${LABEL[m]}</td>` +
      cols.map(([, f], i) => `<td class="${Math.abs(f(m) - best[i]) < 1e-9 ? "best" : ""}">${fmt(f(m))}</td>`).join("") +
      `<td>${fmt(e.query_timing_ms[m], 2)}</td><td>${fmt(M[m].summary.mean, 4)}</td></tr>`).join("") + "</tbody>";

  // --- 2-D density of all pairs
  const h = cmp.hist2d, mid = (ed) => ed.slice(0, -1).map((v, i) => (v + ed[i + 1]) / 2);
  const z = h.counts[0].map((_, yi) => h.counts.map((row) => (row[yi] ? Math.log10(row[yi]) : null)));
  plot("ev-hex", [{ type: "heatmap", x: mid(h.x_edges), y: mid(h.y_edges), z, colorscale: [[0, "#cce3fd"], [0.35, "#6aabf1"], [0.7, "#2370cd"], [1, "#0e3d7e"]],
    colorbar: { title: { text: "log₁₀ pairs", side: "right", font: { size: 11, color: C.ink2 } }, thickness: 10, tickfont: { size: 10, color: C.ink2 } },
    hovertemplate: "Jaccard ≈ %{x:.3f}<br>cosine ≈ %{y:.3f}<br>10^%{z:.1f} pairs<extra></extra>" }],
    { xaxis: { title: { text: "Jaccard" } }, yaxis: { title: { text: "cosine (TF-IDF)" } },
      annotations: [{ x: 0.02, y: 0.98, xref: "paper", yref: "paper", xanchor: "left", yanchor: "top", showarrow: false, align: "left",
        text: `Pearson ${fmt(cmp.correlation.pearson, 2)} · Spearman ${fmt(cmp.correlation.spearman, 2)} · Kendall ${fmt(cmp.correlation.kendall, 2)}`, font: { size: 11, color: C.ink }, bgcolor: "rgba(255,255,255,.85)" }] });

  // --- same vs different category, two small multiples
  const sep = (m, ax, color) => {
    const s = M[m].separation, x = mid(s.hist_edges);
    return [
      { type: "scatter", mode: "lines", x, y: s.hist_same, name: "same category", line: { color, width: 2 }, fill: "tozeroy", fillcolor: color + "2a", xaxis: "x" + ax, yaxis: "y" + ax, legendgroup: "s", showlegend: ax === "", hovertemplate: "same category<br>score %{x:.3f}<extra></extra>" },
      { type: "scatter", mode: "lines", x, y: s.hist_diff, name: "different category", line: { color: C.gray, width: 2, dash: "dot" }, xaxis: "x" + ax, yaxis: "y" + ax, legendgroup: "d", showlegend: ax === "", hovertemplate: "different category<br>score %{x:.3f}<extra></extra>" },
    ];
  };
  const axs = { gridcolor: C.grid, tickfont: { color: C.ink2, size: 11 }, zeroline: false };
  plot("ev-sep", [...sep("cosine", "", C.cos), ...sep("jaccard", "2", C.jac)], {
    grid: { rows: 1, columns: 2, pattern: "independent" },
    xaxis: { title: { text: `cosine · AUC ${fmt(M.cosine.separation.auc)}` } }, xaxis2: { ...axs, title: { text: `Jaccard · AUC ${fmt(M.jaccard.separation.auc)}`, font: { size: 12, color: C.ink2 } } },
    yaxis: { title: { text: "density" } }, yaxis2: axs, legend: { orientation: "h", y: -0.25 } });

  // --- category heatmaps (one sequential hue each)
  const cats = e.dataset.categories;
  const heat = (id, m, scale) => plot(id, [{ type: "heatmap", x: cats, y: cats, z: M[m].category_means, colorscale: scale, showscale: false,
    text: M[m].category_means.map((r) => r.map((v) => fmt(v, 3))), texttemplate: "%{text}", textfont: { size: 11 },
    hovertemplate: "%{y} × %{x}<br>mean %{z:.4f}<extra></extra>" }], { yaxis: { autorange: "reversed" }, margin: { l: 96, r: 10, t: 6, b: 70 } });
  heat("ev-heat-c", "cosine", [[0, "#f2f7fe"], [1, "#1757ac"]]);
  heat("ev-heat-j", "jaccard", [[0, "#fff4ee"], [1, "#b44a12"]]);

  // --- top-k overlap
  const ok = Object.keys(cmp.topk_overlap);
  plot("ev-overlap", [{ type: "bar", x: ok.map((k) => `top-${k}`), y: ok.map((k) => cmp.topk_overlap[k]), marker: { color: C.ink },
    text: ok.map((k) => pct(cmp.topk_overlap[k], 0)), textposition: "outside", cliponaxis: false, hovertemplate: "%{x}: %{y:.1%} shared<extra></extra>" }],
    { yaxis: { range: [0, 1], tickformat: ".0%", title: { text: "articles in both lists" } }, bargap: 0.45,
      annotations: [{ x: 1, y: 1, xref: "paper", yref: "paper", xanchor: "right", showarrow: false, font: { size: 11, color: C.ink2 },
        text: `rank-biased overlap ${fmt(cmp.rbo_mean, 2)} · per-query Spearman ${fmt(cmp.per_query_spearman.mean, 2)}` }] });

  // --- robustness lines
  const lines = (id, xs, series, xTitle, yTitle, xfmt) => plot(id, Object.keys(series).map((m) => ({
    type: "scatter", mode: "lines+markers", name: LABEL[m], x: xs, y: series[m], line: { color: STYLE[m].color, dash: STYLE[m].dash, width: STYLE[m].width }, marker: { size: 7 },
    hovertemplate: `${LABEL[m]}<br>%{x}: %{y:.1%}<extra></extra>` })), { xaxis: { title: { text: xTitle }, ...(xfmt || {}) }, yaxis: { title: { text: yTitle }, tickformat: ".0%" }, legend: { orientation: "h", y: -0.32 } });
  lines("ev-qlen", con.lengths.map(String), con.query_length_p5, "words in the query (first n)", "precision@5", { type: "category" });
  const lv = con.noise_levels.map((p) => `${Math.round(p * 100)}%`);
  lines("ev-del", lv, con.deletion.top10_stability, "words deleted", "top-10 unchanged", { type: "category" });
  lines("ev-rep", lv, con.replacement.top10_stability, "words replaced at random", "top-10 unchanged", { type: "category" });

  // --- length bias
  const lb = cmp.length_bias;
  plot("ev-len", Object.keys(lb.auc).map((m) => ({ type: "scatter", mode: "lines+markers", name: LABEL[m], x: lb.bin_labels, y: lb.auc[m],
    line: { color: STYLE[m].color, dash: STYLE[m].dash, width: STYLE[m].width }, marker: { size: 7 },
    hovertemplate: `${LABEL[m]}<br>length ratio %{x}: AUC %{y:.3f}<extra></extra>` })),
    { xaxis: { title: { text: "shorter / longer article (distinct words)" }, type: "category" }, yaxis: { title: { text: "ROC-AUC" } }, legend: { orientation: "h", y: -0.32 } });

  // --- clustering
  if (e.clustering) {
    const cm = Object.keys(e.clustering), metrics = [["ari", "Adjusted Rand"], ["nmi", "NMI"], ["purity", "Purity"]];
    plot("ev-clu", cm.map((m) => ({ type: "bar", name: LABEL[m], x: metrics.map(([, l]) => l), y: metrics.map(([k]) => e.clustering[m][k]),
      marker: { color: STYLE[m].color }, hovertemplate: `${LABEL[m]}<br>%{x}: %{y:.3f}<extra></extra>` })),
      { barmode: "group", bargap: 0.25, bargroupgap: 0.06, yaxis: { range: [0.6, 1], title: { text: "agreement with categories" } }, legend: { orientation: "h", y: -0.2 } });
  }

  // --- disagreement cases
  const dis = cmp.disagreements, pairRow = (d) => `<div class="pairline"><div><button type="button" class="link" data-a="${d.a}" data-b="${d.b}">${esc(d.title_a)}<br><span class="muted">vs</span> ${esc(d.title_b)}</button>
     <div class="muted">${d.cat_a} vs ${d.cat_b} · ${d.size_a} and ${d.size_b} distinct words, ${d.shared} shared · top cosine words: ${d.top_cosine_terms.slice(0, 3).map(esc).join(", ")}</div></div>
     <div class="vals"><span class="t-c">cos ${fmt(d.cosine)}</span><br><span class="t-j">J ${fmt(d.jaccard)}</span></div></div>`;
  $("#ev-disagree").innerHTML = `
    <div class="case"><h3>Cosine says similar, Jaccard does not</h3>${dis.cosine_high_jaccard_low.map(pairRow).join("")}
      <p class="note">A few rare, repeated words (e.g. a company name) dominate the TF-IDF vectors, so cosine is high although the stories share almost nothing.</p></div>
    <div class="case"><h3>Jaccard says similar, cosine does not</h3>${dis.jaccard_high_cosine_low.map(pairRow).join("")}
      <p class="note">Many ordinary shared words (club, transfer, government) raise the set overlap, but none of them is rare enough to move the TF-IDF vectors.</p></div>`;
  $("#ev-disagree").onclick = (ev) => { const b = ev.target.closest("[data-a]"); if (b) preloadCompare({ doc_id: +b.dataset.a }, { doc_id: +b.dataset.b }); };

  // --- MinHash and LSH
  const mh = e.minhash, perms = Object.keys(mh.n_perm_error);
  plot("ev-mh", [{ type: "scatter", mode: "lines+markers", x: perms, y: perms.map((k) => mh.n_perm_error[k].mae), line: { color: C.jac, width: 2.5 }, marker: { size: 8 },
    name: "mean absolute error", hovertemplate: "%{x} hash functions<br>MAE %{y:.4f}<extra></extra>" }],
    { xaxis: { title: { text: "hash functions (signature length)" }, type: "category" }, yaxis: { title: { text: "mean |estimate − exact Jaccard|" } }, showlegend: false });
  const l = mh.lsh.b32_r4;
  plot("ev-lsh", [
    { type: "scatter", mode: "lines", x: l.bin_centers, y: l.theoretical, name: "theory: 1 − (1 − sʳ)ᵇ", line: { color: C.ink, width: 2 }, hovertemplate: "J = %{x:.2f}<br>theory %{y:.2f}<extra></extra>" },
    { type: "scatter", mode: "markers", x: l.bin_centers, y: l.empirical, name: "measured on BBC pairs", marker: { color: C.jac, size: 9, line: { color: "#fff", width: 1.5 } }, hovertemplate: "J ≈ %{x:.2f}<br>measured %{y:.2f}<extra></extra>" },
  ], { xaxis: { title: { text: "exact Jaccard of the pair" }, range: [0, 1] }, yaxis: { title: { text: "P(candidate)" }, range: [-0.03, 1.05] }, legend: { orientation: "h", y: -0.28 },
    annotations: [{ x: 0.98, y: 0.08, xref: "paper", yref: "paper", xanchor: "right", showarrow: false, align: "right", font: { size: 11, color: C.ink2 },
      text: `${num(l.candidates)} candidates out of ${num(l.total_pairs)} pairs<br>recall for J ≥ 0.5: ${pct(l.recall_j_ge_0_5, 0)}` }] });
}

// ================================================================== MAP
async function initMap() {
  let e;
  try { e = await api("/api/embedding"); } catch (_) { $("#map-missing").hidden = false; return; }
  const cats = Object.keys(CAT);
  for (const [id, m] of [["map-c", "cosine"], ["map-j", "jaccard"]]) {
    const traces = cats.map((c) => {
      const idx = e.category.map((v, i) => (v === c ? i : -1)).filter((i) => i >= 0);
      return { type: "scattergl", mode: "markers", name: c, x: idx.map((i) => e[m][i][0]), y: idx.map((i) => e[m][i][1]),
        customdata: idx, text: idx.map((i) => e.title[i]),
        marker: { color: CAT[c].color, symbol: CAT[c].symbol, size: 6, opacity: 0.8, line: { width: 0 } },
        hovertemplate: `<b>%{text}</b><br>${c} · #%{customdata}<extra></extra>` };
    });
    // direct labels at each category's centre
    const ann = cats.map((c) => {
      const idx = e.category.map((v, i) => (v === c ? i : -1)).filter((i) => i >= 0);
      const med = (k) => idx.map((i) => e[m][i][k]).sort((a, b) => a - b)[Math.floor(idx.length / 2)];
      return { x: med(0), y: med(1), text: c, showarrow: false, font: { size: 13, color: C.ink }, bgcolor: "rgba(255,255,255,.8)", borderpad: 3 };
    });
    await plot(id, traces, { xaxis: { visible: false }, yaxis: { visible: false, scaleanchor: "x" }, annotations: ann, margin: { l: 6, r: 6, t: 6, b: 36 }, legend: { orientation: "h", y: -0.03 } });
    $("#" + id).on("plotly_click", (ev) => openArticle(ev.points[0].customdata));
  }
}

// ================================================================== DATASET
async function initDataset() {
  const o = await api("/api/overview");
  $("#facts").innerHTML = [
    [num(o.raw_rows), "rows in the CSV"], [num(o.duplicates_removed), "exact duplicates removed"], [num(o.n_docs), "articles used"],
    [num(o.n_terms), "distinct terms (vocabulary)"], [Math.round(o.words_per_article.median), "median words per article"],
    [pct(o.tfidf_density, 2), "of the TF-IDF matrix is non-zero"],
  ].map(([v, l]) => `<div><div class="v">${v}</div><div class="l">${l}</div></div>`).join("");
  const cats = o.categories;
  plot("ds-cats", [{ type: "bar", x: cats, y: cats.map((c) => o.category_counts[c]), marker: { color: cats.map((c) => CAT[c].color) },
    text: cats.map((c) => o.category_counts[c]), textposition: "outside", cliponaxis: false, hovertemplate: "%{x}: %{y} articles<extra></extra>" }],
    { yaxis: { title: { text: "articles" } }, bargap: 0.4 });
  plot("ds-len", cats.map((c) => ({ type: "box", name: c, y: o.length_by_category[c], marker: { color: CAT[c].color, size: 3 }, line: { width: 1.5 }, boxpoints: "outliers",
    hovertemplate: `${c}<br>%{y} distinct terms<extra></extra>` })), { showlegend: false, yaxis: { title: { text: "distinct terms per article" } } });
  $("#ds-terms").innerHTML = cats.map((c) => `<div><h4>${catDot(c)}</h4><ol>${o.top_terms[c].map((t) => `<li>${esc(t.term)}</li>`).join("")}</ol></div>`).join("");
  $("#measure-list").innerHTML = Object.entries(o.measures).map(([k, v]) => `<li><b>${LABEL[k] || k}</b>: ${esc(v)}</li>`).join("");
  const sel = $("#browse-cat"); sel.innerHTML += cats.map((c) => `<option value="${c}">${c}</option>`).join("");
  let offset = 0;
  const load = async (reset) => {
    if (reset) offset = 0;
    const q = encodeURIComponent($("#browse-q").value.trim()), c = sel.value;
    const r = await api(`/api/articles?limit=40&offset=${offset}${c ? `&category=${c}` : ""}${q ? `&q=${q}` : ""}`);
    const rows = r.items.map((a) => `<tr data-id="${a.doc_id}"><td>#${a.doc_id}</td><td class="l">${esc(a.title)}</td><td class="l">${catDot(a.category)}</td><td>${a.n_words}</td><td>${a.n_terms}</td></tr>`).join("");
    const t = $("#browse");
    if (reset) t.innerHTML = `<thead><tr><th>#</th><th class="l">Opening words</th><th class="l">Category</th><th>Words</th><th>Terms</th></tr></thead><tbody>${rows}</tbody>`;
    else $("tbody", t).insertAdjacentHTML("beforeend", rows);
    offset += r.items.length;
    t.dataset.more = offset < r.total ? "1" : "";
    t.caption?.remove();
    t.insertAdjacentHTML("afterbegin", `<caption style="caption-side:bottom;text-align:left;padding:8px 10px" class="muted">${num(Math.min(offset, r.total))} of ${num(r.total)} articles${offset < r.total ? ' · <a href="#" id="more">show more</a>' : ""}</caption>`);
  };
  $("#browse").onclick = (ev) => {
    if (ev.target.id === "more") { ev.preventDefault(); load(false); return; }
    const tr = ev.target.closest("tr[data-id]"); if (tr) openArticle(+tr.dataset.id);
  };
  let timer; $("#browse-q").oninput = () => { clearTimeout(timer); timer = setTimeout(() => load(true), 250); };
  sel.onchange = () => load(true);
  load(true);
}

// ================================================================== boot
const PAGES = {
  search: initSearch, compare: initCompare, evaluation: initEvaluation, map: initMap, dataset: initDataset,
  method: () => { if (!loaded.dataset) { loaded.dataset = true; initDataset(); } },
};
$(".drawer-close").addEventListener("click", closeDrawer);
route();
