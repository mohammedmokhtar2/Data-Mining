"""Build report/NewsSim_Report.pdf from results/evaluation.json, screenshots and source code.

    python report/build_report.py      (needs Google Chrome / Chromium for PDF printing)
"""
import html
import inspect
import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from newssim import corpus as corpus_mod, preprocessing, similarity, evaluation  # noqa: E402

E = json.loads((ROOT / "results/evaluation.json").read_text())
M, CMP, CON = E["measures"], E["comparison"], E["consistency"]
D = E["dataset"]
OUT = ROOT / "report"


def f(x, d=3):
    return f"{x:.{d}f}"


def p(x, d=1):
    return f"{100 * x:.{d}f}%"


def code(obj, title):
    src = html.escape(inspect.getsource(obj))
    return f'<div class="listing"><div class="lt">{title}</div><pre>{src}</pre></div>'


def img(name, cap, n):
    return f'<figure class="shot"><img src="screens/{name}.png"><figcaption>Figure {n}: {cap}</figcaption></figure>'


def chart(name, cap, n):
    return f'<figure><img src="../results/figures/{name}.png"><figcaption>Figure {n}: {cap}</figcaption></figure>'


LABEL = {"jaccard": "Jaccard (word sets)", "cosine": "Cosine (TF-IDF)", "cosine_sublinear": "Cosine (log-TF-IDF)",
         "cosine_tf": "Cosine (raw TF)", "ochiai": "Ochiai (binary cosine)", "weighted_jaccard": "Weighted Jaccard",
         "shingle_jaccard": "Jaccard (2-shingles)", "minhash": "MinHash Jaccard (128)"}

rows = "".join(
    f"<tr class='{'main' if m in ('jaccard', 'cosine') else ''}'><td>{LABEL[m]}</td><td>{f(M[m]['precision_at_k']['1'])}</td>"
    f"<td>{f(M[m]['precision_at_k']['10'])}</td><td>{f(M[m]['map'])}</td><td>{f(M[m]['mrr'])}</td>"
    f"<td>{f(M[m]['ndcg_at_10'])}</td><td>{p(M[m]['knn_accuracy'])}</td><td>{f(M[m]['separation']['auc'])}</td>"
    f"<td>{f(E['query_timing_ms'][m], 2)}</td></tr>" for m in LABEL)

ql = CON["query_length_p5"]
qrows = "".join(f"<tr><td>{n}</td><td>{p(ql['cosine'][i])}</td><td>{p(ql['jaccard'][i])}</td><td>{p(ql['weighted_jaccard'][i])}</td></tr>"
                for i, n in enumerate(CON["lengths"]))
st = CON["deletion"]["top10_stability"]
srows = "".join(f"<tr><td>{int(l*100)}%</td><td>{p(st['cosine'][i],0)}</td><td>{p(st['jaccard'][i],0)}</td>"
                f"<td>{p(CON['replacement']['top10_stability']['cosine'][i],0)}</td><td>{p(CON['replacement']['top10_stability']['jaccard'][i],0)}</td></tr>"
                for i, l in enumerate(CON["noise_levels"]))
clu = E.get("clustering", {})
crows = "".join(f"<tr><td>{LABEL[m]}</td><td>{f(v['ari'])}</td><td>{f(v['nmi'])}</td><td>{f(v['purity'])}</td></tr>" for m, v in clu.items())
dis = CMP["disagreements"]
drows = "".join(f"<tr><td>{html.escape(d['title_a'])}<br><i>vs</i> {html.escape(d['title_b'])}</td><td>{d['cat_a']}/{d['cat_b']}</td><td>{f(d['cosine'])}</td><td>{f(d['jaccard'])}</td></tr>"
                for d in dis["cosine_high_jaccard_low"][:3] + dis["jaccard_high_cosine_low"][:3])
ex = E["example"]
exrows = "".join(f"<tr><td>{i+1}</td><td>{html.escape(c['title'][:55])}</td><td>{c['category']}</td><td>{f(c['score'])}</td>"
                 f"<td>{html.escape(j['title'][:55])}</td><td>{j['category']}</td><td>{f(j['score'])}</td></tr>"
                 for i, (c, j) in enumerate(zip(ex["cosine"][:5], ex["jaccard"][:5])))
pt = CMP["paired_test_p10"]; pa = CMP["paired_test_ap"]
lsh = E["minhash"]["lsh"]["b32_r4"]
t = E["query_timing_ms"]

HTML = f"""<!doctype html><html><head><meta charset="utf-8"><title>NewsSim Report</title><style>
@page {{ size: A4; margin: 18mm 16mm 18mm 16mm; }}
body {{ font: 10.5pt/1.5 "Segoe UI", "DejaVu Sans", Arial, sans-serif; color:#1b3350; }}
h1 {{ font-size: 17pt; margin: 18px 0 6px; border-bottom: 2px solid #1b3350; padding-bottom: 4px; page-break-after: avoid; }}
h2 {{ font-size: 12.5pt; margin: 14px 0 4px; page-break-after: avoid; }}
p {{ margin: 5px 0; text-align: justify; }}
.cover {{ height: 255mm; display:flex; flex-direction:column; align-items:center; text-align:center; page-break-after: always; }}
.cover img {{ width: 120px; margin-top: 4mm; }}
.cover .t {{ font-size: 30pt; font-weight: 700; margin-top: 10mm; letter-spacing: -0.5px; }}
.cover .s {{ font-size: 14pt; color:#51637a; margin-top: 2mm; }}
.lenses {{ margin: 8mm 0 4mm; }}
.cover table {{ margin: 6mm auto 0; border-collapse: collapse; font-size: 11pt; width: 75%; }}
.cover td, .cover th {{ padding: 5px 10px; border-bottom: 1px solid #dde4ec; text-align:left; }}
.cover .meta {{ margin-top: auto; font-size: 11pt; }}
.cover .meta td:first-child {{ color:#51637a; width: 45%; }}
table.d {{ border-collapse: collapse; width: 100%; font-size: 9pt; margin: 6px 0 10px; page-break-inside: avoid; }}
table.d th {{ background:#eef2f6; text-align:left; padding: 4px 6px; }}
table.d td {{ padding: 3px 6px; border-bottom: 1px solid #dde4ec; }}
table.d tr.main td {{ font-weight: 700; }}
.cap {{ font-size: 9pt; color:#51637a; margin-top: -4px; }}
figure {{ margin: 8px 0 12px; page-break-inside: avoid; text-align:center; }}
figure img {{ max-width: 100%; }}
figure.shot img {{ max-height: 118mm; border: 1px solid #dde4ec; }}
figcaption {{ font-size: 9pt; color:#51637a; margin-top: 4px; }}
.listing {{ page-break-inside: avoid; margin: 6px 0 8px; }}
.lt {{ font-size: 9pt; font-weight: 700; color:#51637a; }}
pre {{ font: 7.6pt/1.35 "DejaVu Sans Mono", Consolas, monospace; background:#f5f7fa; border:1px solid #dde4ec; padding:6px 8px; white-space: pre-wrap; margin: 2px 0; }}
.box {{ background:#f3f6f9; border-left: 4px solid #257de0; padding: 6px 10px; margin: 8px 0; }}
.c {{ color:#257de0; font-weight:600; }} .j {{ color:#b44a12; font-weight:600; }}
ul {{ margin: 4px 0; padding-left: 20px; }}
</style></head><body>

<div class="cover">
  <img src="assets/hnu_logo.png">
  <div style="font-size:12pt;margin-top:3mm">Faculty of Engineering · Intelligent Systems Engineering Program</div>
  <div class="t">NewsSim</div>
  <div class="s">Document Similarity using Jaccard vs Cosine<br>on the BBC News Dataset</div>
  <svg class="lenses" width="120" height="70" viewBox="0 0 120 70"><circle cx="45" cy="35" r="30" fill="#257de0" fill-opacity=".85"/><circle cx="75" cy="35" r="30" fill="#f47230" fill-opacity=".8"/></svg>
  <div style="font-size:12pt">Data Mining · Course Project Report</div>
  <table><tr><th>Student Name</th><th>Student ID</th></tr>
    <tr><td>Mohammed Mokhtar Soliman</td><td>921220132</td></tr>
    <tr><td>Karim Mohamed Helmy Mohamed</td><td>921220107</td></tr>
    <tr><td>Eyad Ahmad Mohamed</td><td>921220029</td></tr>
    <tr><td>Amr Khaled Metwally</td><td>921220101</td></tr>
    <tr><td>Tarek Shereen Mohamed</td><td>921220064</td></tr></table>
  <table class="meta"><tr><td>Supervised by</td><td>Dr. Shahira</td></tr>
    <tr><td>Teaching Assistant</td><td>Eng. Karim Mokhtar</td></tr>
    <tr><td>Course</td><td>Data Mining</td></tr><tr><td>Date</td><td>December 2026</td></tr></table>
</div>

<h1>1. Main Idea and Objectives</h1>
<p><b>Problem.</b> Many text-mining tasks (related-article suggestions, near-duplicate detection, clustering, search) need a number
that says how similar two documents are. The answer depends on how a document is <i>represented</i> and which <i>measure</i> compares the
representations. This project compares the two classic choices on a real news corpus:</p>
<ul><li><span class="j">Jaccard similarity</span> on a <b>set-based</b> representation: J(A,B) = |A∩B| / |A∪B|.</li>
<li><span class="c">Cosine similarity</span> on a <b>vector-based</b> TF-IDF representation: cos(u,v) = u·v / (‖u‖‖v‖).</li></ul>
<p><b>Main idea.</b> Both measures are computed on exactly the same cleaned tokens and the same vocabulary, so every difference in the
results is caused by the representation and the measure only. We then go beyond a single example and evaluate both measures
quantitatively on all {D['n_docs']:,} articles, as required by the project's evaluation metrics: <b>similarity score comparison</b> and <b>consistency</b>.</p>
<p><b>Objectives.</b></p>
<ul><li>Clean the BBC News dataset and tokenize it with one shared preprocessing function.</li>
<li>Build set-based (binary incidence matrix) and vector-based (TF-IDF) representations on one vocabulary.</li>
<li>Implement Jaccard and cosine both as readable reference formulas and as fast sparse-matrix versions (verified equal by unit tests).</li>
<li>Compare the scores (distributions, correlation, separation of same/different-category pairs).</li>
<li>Measure consistency: agreement between the two rankings, and stability under shortened, cut or noisy queries.</li>
<li>Add variants (weighted Jaccard, log-TF-IDF cosine, Ochiai, shingles, MinHash + LSH) and an interactive web dashboard.</li></ul>
<div class="box"><b>Headline findings.</b> With whole articles as queries, Jaccard is at least as good as cosine
(Precision@10 {p(M['jaccard']['precision_at_k']['10'])} vs {p(M['cosine']['precision_at_k']['10'])}, Wilcoxon p {'&lt; 0.001' if pt['p_value']<0.001 else f(pt['p_value'])};
MAP {f(M['jaccard']['map'])} vs {f(M['cosine']['map'])}, not significant, p = {f(pa['p_value'],2)}). With short queries cosine wins
(Precision@5 at 5 words: {p(ql['cosine'][0])} vs {p(ql['jaccard'][0])}), and cosine is clearly more <b>consistent</b> when the query is damaged
(top-10 kept after deleting 30% of words: {p(st['cosine'][2],0)} vs {p(st['jaccard'][2],0)}). Their scores correlate strongly
(Spearman {f(CMP['correlation']['spearman'],2)}) but their top-10 lists share only {p(CMP['topk_overlap']['10'],0)} of articles.</div>

<h1>2. Dataset</h1>
<p>BBC News (Greene &amp; Cunningham, 2006): {D['cleaning']['raw_rows']:,} articles in five categories (business, entertainment,
politics, sport, tech). No missing values; <b>{D['cleaning']['exact_duplicates']} exact duplicate articles</b> were removed (duplicates detected on the
text, so one story can never fill several result slots), leaving <b>{D['n_docs']:,} articles</b>. After cleaning the vocabulary has
<b>{D['n_terms']:,} terms</b>; an article has on average {D['terms_per_article']['mean']:.0f} distinct terms (median {D['terms_per_article']['median']:.0f});
the TF-IDF matrix is only {p(D['tfidf_density'],2)} non-zero, so all computations use sparse matrices.</p>
{img('dataset', 'Dataset page of the dashboard: cleaning summary, category sizes, article lengths and the most characteristic words per category.', 1)}

<h1>3. Methodology (Pipeline)</h1>
<h2>3.1 Tokenize documents</h2>
<p>One function, <code>tokenize()</code>, is used for the corpus, user queries, the evaluation, the API and the tests. It lower-cases,
keeps alphabetic runs only, drops tokens shorter than 2 letters and removes 329 stop words (scikit-learn's list plus fragments such as "s" from "Ocean's"
and the ubiquitous "said"). This fixes two problems of our first version: the notebook and the app used different preprocessing,
and the notebook's Jaccard compared the query against the <i>raw</i> article text.</p>
<h2>3.2 Set-based and vector-based representations</h2>
<p>A single <code>CountVectorizer</code> builds the document-term count matrix. From it we derive the <b>binary incidence matrix</b> B
(row = the set of distinct words of an article) and the <b>TF-IDF matrix</b> X with smoothed IDF, idf(t) = ln((1+n)/(1+df(t))) + 1, and
L2-normalised rows. Because both share one vocabulary, every score can be explained word by word.</p>
<h2>3.3 Jaccard and cosine similarity</h2>
<p>For one query against all articles, |A∩B| for every article is one sparse product B·q, and |A∪B| = |A| + |B| − |A∩B|. For all
pairs, B·Bᵀ gives all 2.26 million intersections at once; cosine is X·Xᵀ. The vectorised Jaccard needs {f(t['jaccard'],2)} ms per query
versus {f(t['jaccard_python_loop_v1'],1)} ms for the v1 Python loop (about {t['jaccard_python_loop_v1']/t['jaccard']:.0f}× faster). Note that query words that never appear in the
corpus cannot be shared but still enlarge the union; the code counts them correctly.</p>
<h2>3.4 Comparing similarity behaviour</h2>
<p>Each of the {D['n_docs']:,} articles is used once as a query against all others (leave-one-out). An article from the same category is
counted as relevant. We report Precision@k, MAP, MRR, nDCG@10, 10-NN category accuracy and the ROC-AUC of separating same-category
from different-category pairs, plus Pearson/Spearman/Kendall correlation, top-k overlap, rank-biased overlap, robustness tests,
spectral clustering and MinHash/LSH. 95% confidence intervals use 2,000 bootstrap resamples and measures are compared with a paired Wilcoxon test.</p>

<h1>4. Main Features and Functionalities</h1>
<table class="d"><tr><th>Feature</th><th>What it does</th></tr>
<tr><td>Shared core package <code>newssim/</code></td><td>Preprocessing, representations, 8 similarity measures, search engine and explanations.</td></tr>
<tr><td>Search page</td><td>Paste any text; cosine and Jaccard top-k lists face each other, lines connect articles found by both; per-result explanation (shared words, words carrying the cosine score); score distributions; category vote.</td></tr>
<tr><td>Compare page</td><td>Any two articles or texts: all 8 measures, a proportional Venn diagram of the word sets with the Jaccard upper bound, and cosine term contributions.</td></tr>
<tr><td>Evaluation dashboard</td><td>Interactive versions of every result in Section 6.</td></tr>
<tr><td>Document map</td><td>t-SNE maps of the corpus built from 1−cosine and 1−Jaccard distances; click a point to read the article and its neighbours.</td></tr>
<tr><td>Dataset explorer</td><td>Cleaning summary, statistics, characteristic words, searchable article browser.</td></tr>
<tr><td>REST API (FastAPI)</td><td><code>/api/search</code>, <code>/api/compare</code>, <code>/api/article/{{id}}</code>, <code>/api/evaluation</code> …, auto-documented at <code>/docs</code>.</td></tr>
<tr><td>Analysis notebook</td><td><code>notebooks/02_newssim_analysis.ipynb</code>: the whole pipeline step by step with outputs, using the same package.</td></tr>
<tr><td>Reproducible evaluation</td><td><code>scripts/run_evaluation.py</code> recomputes every number in ≈ 95 s; 19 unit/API tests (<code>pytest</code>).</td></tr></table>
{img('search_top', 'Search page with the original test query. Cosine favours articles naming the clubs (Liverpool, Man Utd); Jaccard favours general football vocabulary. 3 of 10 articles are found by both.', 2)}
{img('compare', 'Compare page: "Virgin Blue" (airline) vs "Virgin Radio". One rare repeated word gives cosine 0.418, while the sets share only 3 of 169 words (Jaccard 0.018).', 3)}

<h1>5. Source Code and Explanation of Key Parts</h1>
<p>Project layout: <code>newssim/</code> (core), <code>server/</code> (FastAPI + dashboard), <code>notebooks/02_newssim_analysis.ipynb</code>, <code>scripts/run_evaluation.py</code>, <code>tests/</code>,
<code>results/</code>, <code>report/</code>; the original notebook and Streamlit app are kept in <code>notebooks/</code> and <code>legacy/</code>.</p>
<h2>5.1 Tokenization (newssim/preprocessing.py)</h2>
<p>The single source of truth for turning text into tokens; the regular expression keeps letters only and the list comprehensions remove short words and stop words.</p>
{code(preprocessing.tokenize, 'Listing 1: tokenize()')}
<h2>5.2 Representations (newssim/corpus.py)</h2>
<p>Counts, binary sets and TF-IDF are built from one vectorizer, so column j means the same word in every matrix. A query goes through exactly the same steps.</p>
{code(corpus_mod.Corpus.__init__, 'Listing 2: Corpus.__init__: set-based and vector-based representations')}
{code(corpus_mod.Corpus.make_query, 'Listing 3: processing a user query identically to the corpus')}
<h2>5.3 Jaccard and cosine (newssim/similarity.py)</h2>
<p>The reference formulas follow the definitions line by line; the vectorised versions compute the same numbers for the whole corpus with one sparse product (the tests check equality).</p>
{code(similarity.jaccard, 'Listing 4: reference Jaccard')}
{code(similarity.cosine, 'Listing 5: reference cosine')}
{code(similarity.jaccard_to_corpus, 'Listing 6: vectorised Jaccard of a query against all articles')}
{code(similarity.pairwise_jaccard, 'Listing 7: all-pairs Jaccard matrix with B·Bᵀ')}
<h2>5.4 Evaluation (newssim/evaluation.py)</h2>
<p>Leave-one-out retrieval: rank all other articles for every query, mark same-category results as relevant, and average Precision@k, AP, reciprocal rank and nDCG.</p>
{code(evaluation.retrieval_metrics, 'Listing 8: retrieval metrics')}
{code(evaluation.topk_overlap, 'Listing 9: consistency between measures: top-k overlap')}
<h2>5.5 Web API (server/app.py)</h2>
<p>The FastAPI endpoint <code>/api/search</code> processes the query once, scores it with both measures, ranks each list, records where each article sits in the other measure's ranking, and returns explanations and agreement statistics that the dashboard draws.</p>

<h1>6. Results and Evaluation</h1>
<h2>6.1 Similarity score comparison</h2>
<table class="d"><tr><th>Measure</th><th>P@1</th><th>P@10</th><th>MAP</th><th>MRR</th><th>nDCG@10</th><th>10-NN acc.</th><th>ROC-AUC</th><th>ms/query</th></tr>{rows}</table>
{chart('fig_retrieval', 'Precision@k for every measure (left) and MAP with 95% bootstrap confidence intervals (right).', 4)}
<p class="cap">Table 1: leave-one-out retrieval over {D['n_docs']:,} queries. MAP 95% CI: cosine [{f(M['cosine']['map_ci'][0])}, {f(M['cosine']['map_ci'][1])}], Jaccard [{f(M['jaccard']['map_ci'][0])}, {f(M['jaccard']['map_ci'][1])}].</p>
<p><b>Scale.</b> The scores live on very different scales: mean cosine over all pairs is {f(M['cosine']['summary']['mean'],4)}, mean Jaccard {f(M['jaccard']['summary']['mean'],4)}. Jaccard divides by the union,
so it is capped by the length ratio: J ≤ min(|A|,|B|)/max(|A|,|B|). Raw percentages of the two measures must therefore not be compared; rankings can.</p>
<p><b>Correlation.</b> Over all 2.26 M pairs: Pearson {f(CMP['correlation']['pearson'],2)}, Spearman {f(CMP['correlation']['spearman'],2)}, Kendall {f(CMP['correlation']['kendall'],2)}. The measures agree on the broad picture.
<b>Separation.</b> Cosine separates same-category from different-category pairs slightly better (AUC {f(M['cosine']['separation']['auc'])} vs {f(M['jaccard']['separation']['auc'])}).
<b>Retrieval.</b> At the very top of the ranking Jaccard does better on full articles (P@10 {f(M['jaccard']['precision_at_k']['10'])} vs {f(M['cosine']['precision_at_k']['10'])}; Jaccard better on {pt['b_better']} queries, cosine on {pt['a_better']}, p &lt; 0.001), while MAP is a statistical tie.
The best measures are the two that combine both ideas: <b>weighted Jaccard</b> on TF-IDF (MAP {f(M['weighted_jaccard']['map'])}) and <b>cosine on log-TF-IDF</b> (MAP {f(M['cosine_sublinear']['map'])}).</p>
{chart('fig_scores', 'Left: Jaccard vs cosine for every pair of articles. Middle/right: score distributions of same-category and different-category pairs.', 5)}
{chart('fig_heatmaps', 'Mean similarity between and within the five categories. The diagonal (same category) is highest for both measures.', 6)}
<p><b>Original test query.</b> Table 2 repeats the v1 example with the corrected pipeline: Jaccard now finds relevant sport articles (best score 0.086 instead of 0.044 in v1).</p>
<table class="d"><tr><th>#</th><th>Cosine result</th><th>Cat.</th><th>Score</th><th>Jaccard result</th><th>Cat.</th><th>Score</th></tr>{exrows}</table>
<p class="cap">Table 2: top-5 for "Manchester United won an important football match…".</p>

<h2>6.2 Consistency</h2>
<p><b>Agreement between the measures.</b> Average overlap of the two top-k lists: top-1 {p(CMP['topk_overlap']['1'],0)}, top-10 {p(CMP['topk_overlap']['10'],0)}, top-50 {p(CMP['topk_overlap']['50'],0)};
rank-biased overlap {f(CMP['rbo_mean'],2)}; per-query Spearman over full rankings {f(CMP['per_query_spearman']['mean'],2)}. So the measures order the bulk of the corpus alike
but frequently disagree on <i>which</i> articles are the closest.</p>
{chart('fig_consistency', 'Left: how many articles the two top-k lists share. Right: Precision@5 when the query is only the first n words of an article.', 7)}
<table class="d"><tr><th>Query length (first n words)</th><th>Cosine P@5</th><th>Jaccard P@5</th><th>Weighted Jaccard P@5</th></tr>{qrows}</table>
<p class="cap">Table 3: effect of query length. Cosine wins below ≈20 words (IDF matters when few words are available); Jaccard wins for long queries.</p>
<table class="d"><tr><th>Words removed / replaced</th><th>Cosine (deletion)</th><th>Jaccard (deletion)</th><th>Cosine (random replacement)</th><th>Jaccard (random replacement)</th></tr>{srows}</table>
<p class="cap">Table 4: share of the original top-10 that is still returned (400 random queries). Cosine is consistently more stable.</p>
{chart('fig_robustness', 'Share of the original top-10 that survives when words of the query are deleted (left) or replaced by random corpus words (right).', 8)}
<p><b>Length bias.</b> Jaccard's AUC falls to {f(CMP['length_bias']['auc']['jaccard'][0])} for pairs whose length ratio is below 0.2, against {f(CMP['length_bias']['auc']['cosine'][0])} for cosine, confirming the union penalty on pairs of very different length.</p>
<p><b>Clustering.</b> Spectral clustering (5 clusters) on each similarity matrix, compared with the true categories:</p>
{chart('fig_length_clustering', 'Left: same-vs-different AUC by length ratio of the pair (Jaccard suffers most for very unequal lengths). Right: spectral clustering on each similarity matrix.', 9)}
<table class="d"><tr><th>Measure</th><th>ARI</th><th>NMI</th><th>Purity</th></tr>{crows}</table>
<h2>6.3 Where the measures disagree</h2>
<table class="d"><tr><th>Pair</th><th>Categories</th><th>Cosine</th><th>Jaccard</th></tr>{drows}</table>
<p class="cap">Table 5: first three rows: cosine in the top 0.1% but Jaccard low; last three: the opposite. Cosine can be fooled by one rare repeated word ("virgin", "ethnic"); Jaccard by many ordinary shared words.</p>
<h2>6.4 Scaling Jaccard: MinHash and LSH</h2>
<p>MinHash signatures estimate Jaccard with mean absolute error {f(E['minhash']['n_perm_error']['128']['mae'],4)} at 128 hash functions. LSH with 32 bands × 4 rows (threshold ≈ {f(lsh['threshold'],2)}) proposes only
{lsh['candidates']:,} of {lsh['total_pairs']:,} pairs as candidates yet finds {p(lsh['recall_j_ge_0_5'],0)} of the {lsh['pairs_j_ge_0_5']} near-duplicate pairs with J ≥ 0.5; the measured candidate
probability follows the theoretical S-curve 1 − (1 − sʳ)ᵇ.</p>
{chart('fig_minhash', 'Left: MinHash error falls with signature length. Right: measured LSH candidate probability follows the theoretical S-curve.', 10)}
{img('map', 't-SNE maps of the corpus from cosine (left) and Jaccard (right) distances; both recover the five categories, sport and politics most clearly.', 11)}

<h1>7. Conclusion</h1>
<p>Jaccard and cosine agree on the overall structure of the BBC corpus but behave differently in practice. <b>Jaccard</b> is simple,
interpretable and, for long documents, retrieves same-topic articles as well as or better than cosine; but its scores are compressed,
punished by length differences and less stable when the query is short or noisy. <b>Cosine on TF-IDF</b> is length-normalised and
weights rare words, which makes it the better and more consistent choice for short user queries, at the risk of over-trusting a single rare
word. Combining the ideas (weighted Jaccard, log-TF-IDF cosine) gives the best results, and MinHash + LSH makes Jaccard scale to large
collections. The project delivers a reusable, tested package, a reproducible evaluation and an interactive dashboard.</p>
<h2>How to run</h2>
<pre>pip install -r requirements.txt
python scripts/run_evaluation.py        # recompute results (~95 s)
python scripts/make_figures.py          # report charts
python scripts/make_notebook.py         # re-run the analysis notebook
uvicorn server.app:app                  # open http://127.0.0.1:8000
pytest                                  # 19 tests</pre>
<h1>References</h1>
<p style="font-size:9pt">Broder, A. (1997) On the resemblance and containment of documents. <i>Compression and Complexity of Sequences</i>.<br>
Greene, D. and Cunningham, P. (2006) Practical solutions to the problem of diagonal dominance in kernel document clustering. <i>ICML</i>.<br>
Jaccard, P. (1901) Étude comparative de la distribution florale… <i>Bull. Soc. Vaudoise Sci. Nat.</i> 37.<br>
Leskovec, J., Rajaraman, A. and Ullman, J. (2020) <i>Mining of Massive Datasets</i>, 3rd ed., ch. 3. Cambridge University Press.<br>
Manning, C., Raghavan, P. and Schütze, H. (2008) <i>Introduction to Information Retrieval</i>. Cambridge University Press.<br>
Pedregosa, F. et al. (2011) Scikit-learn: Machine learning in Python. <i>JMLR</i> 12.<br>
Salton, G., Wong, A. and Yang, C. (1975) A vector space model for automatic indexing. <i>CACM</i> 18(11).<br>
Webber, W., Moffat, A. and Zobel, J. (2010) A similarity measure for indefinite rankings. <i>ACM TOIS</i> 28(4).</p>
</body></html>"""

(OUT / "report.html").write_text(HTML, encoding="utf-8")
chrome = shutil.which("google-chrome") or shutil.which("chromium") or shutil.which("chromium-browser")
subprocess.run([chrome, "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                f"--print-to-pdf={OUT / 'NewsSim_Report.pdf'}", (OUT / "report.html").as_uri()],
               check=True, capture_output=True)
print("wrote", OUT / "NewsSim_Report.pdf")
