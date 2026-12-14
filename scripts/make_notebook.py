"""Create and execute notebooks/02_newssim_analysis.ipynb (the corrected v2 walkthrough).

    python scripts/make_notebook.py
"""
from pathlib import Path

import nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "notebooks" / "02_newssim_analysis.ipynb"

md = nbformat.v4.new_markdown_cell
code = nbformat.v4.new_code_cell

cells = [
    md("# NewsSim v2: Document Similarity using Jaccard vs Cosine\n\n"
       "This notebook walks through the project pipeline with the shared `newssim` package, so every step here is "
       "exactly what the web app and the evaluation script run:\n\n"
       "1. Tokenize documents\n2. Create set-based and vector-based representations\n3. Compute Jaccard similarity\n"
       "4. Compute cosine similarity\n5. Compare similarity behaviour (score comparison and consistency)\n\n"
       "It replaces `01_original_exploration.ipynb`, whose Jaccard compared the query against the *raw* article text "
       "and whose preprocessing differed from the app."),
    code("import sys, json\nfrom pathlib import Path\nROOT = Path.cwd().parent if Path.cwd().name == 'notebooks' else Path.cwd()\n"
         "sys.path.insert(0, str(ROOT))\n\nimport numpy as np\nimport pandas as pd\n"
         "from newssim import Corpus, tokenize, jaccard, cosine\nfrom newssim import evaluation as ev\n"
         "from newssim.similarity import pairwise_jaccard, pairwise_cosine"),
    md("## 1. Load and clean the dataset\nExact duplicate articles are removed (detected on the text)."),
    code("c = Corpus()\nrep = c.cleaning\nprint(f'raw rows: {rep.raw_rows}, missing: {rep.missing_values}, '\n"
         "      f'duplicates removed: {rep.exact_duplicates}, final: {rep.final_rows}')\n"
         "pd.DataFrame({'raw': rep.raw_category_counts, 'after cleaning': rep.final_category_counts})"),
    md("## 2. Tokenize documents\nOne function is used for the corpus **and** for queries."),
    code("sample = c.df.at[0, 'text'][:200]\nprint(sample)\nprint(tokenize(sample))"),
    md("## 3. Set-based and vector-based representations\nBoth are built on one shared vocabulary."),
    code("print('binary (set) matrix :', c.binary.shape, ' non-zeros:', c.binary.nnz)\n"
         "print('TF-IDF matrix       :', c.tfidf.shape)\n"
         "doc = 0\nterms = set(c.df.at[doc, 'tokens'])\nrow = c.tfidf[doc].toarray().ravel()\n"
         "top = np.argsort(-row)[:8]\nprint('set size of article 0:', len(terms))\n"
         "print('highest TF-IDF words:', [(c.vocab[i], round(row[i], 3)) for i in top])"),
    md("## 4. Jaccard and cosine on a worked example\nThe reference formulas and the vectorised versions give the same numbers."),
    code("query = ('Manchester United won an important football match after scoring three goals against Liverpool. '\n"
         "         'The team played very well and fans celebrated the victory.')\nq = c.make_query(query)\n"
         "print('query tokens:', q.tokens)\n\nrows = []\nfor m in ['cosine', 'jaccard']:\n"
         "    idx, sc = c.search(q, m, top_k=5)\n    for r, (i, s) in enumerate(zip(idx, sc), 1):\n"
         "        rows.append({'measure': m, 'rank': r, 'category': c.labels[i], 'score': round(s, 4), 'article': c.df.at[i, 'title']})\n"
         "pd.DataFrame(rows)"),
    code("best = int(c.search(q, 'jaccard', 1)[0][0])\nref = jaccard(q.terms, set(c.df.at[best, 'tokens']))\n"
         "fast = c.query_scores(q, 'jaccard')[best]\nprint(f'reference Jaccard = {ref:.6f}, vectorised = {fast:.6f}')\n"
         "print('explanation:', c.explain_jaccard(q, best))"),
    md("## 5. Compare similarity behaviour on all pairs\nAll 2,126 × 2,126 scores, computed with two sparse products."),
    code("J = pairwise_jaccard(c.binary)\nC = pairwise_cosine(c.tfidf)\nj, cv = ev.upper(J), ev.upper(C)\n"
         "print('pairs:', len(j))\nprint('Jaccard', {k: round(v, 4) for k, v in ev.score_summary(j).items()})\n"
         "print('cosine ', {k: round(v, 4) for k, v in ev.score_summary(cv).items()})\n"
         "print('correlation:', ev.correlations(j, cv))"),
    md("### Retrieval quality (leave-one-out, same category = relevant)"),
    code("res = {m: ev.retrieval_metrics(S, c.labels) for m, S in [('jaccard', J), ('cosine', C)]}\n"
         "pd.DataFrame({m: {'P@1': r['precision_at_k'][1], 'P@10': r['precision_at_k'][10], 'MAP': r['map'],\n"
         "                  'MRR': r['mrr'], 'nDCG@10': r['ndcg_at_10'], '10-NN accuracy': r['knn_accuracy']}\n"
         "              for m, r in res.items()}).round(3)"),
    code("same = ev.same_category_mask(c.labels)\nfor m, v in [('jaccard', j), ('cosine', cv)]:\n"
         "    s = ev.separation(v, same)\n    print(f\"{m:8s} AUC={s['auc']:.3f}  mean same={s['mean_same']:.4f}  mean different={s['mean_diff']:.4f}\")\n"
         "print('paired Wilcoxon on P@10:', ev.paired_test(res['cosine']['_p10'], res['jaccard']['_p10']))"),
    md("### Consistency between the two measures"),
    code("print('top-k overlap:', ev.topk_overlap(res['jaccard']['_order'], res['cosine']['_order']))"),
    md("### Full evaluation\n`scripts/run_evaluation.py` adds query-length, deletion and noise robustness, length bias, "
       "clustering and MinHash/LSH. Its saved results:"),
    code("E = json.loads((ROOT / 'results' / 'evaluation.json').read_text())\ncon = E['consistency']\n"
         "pd.DataFrame(con['query_length_p5'], index=con['lengths']).round(3).rename_axis('query words')"),
    code("pd.DataFrame(con['deletion']['top10_stability'], index=[f'{int(p*100)}%' for p in con['noise_levels']])"
         ".round(3).rename_axis('words deleted')"),
    md("## Conclusion\nWith whole articles Jaccard ranks as well as or better than cosine at the top, but cosine is better "
       "for short queries and clearly more stable when the query is damaged. See `report/NewsSim_Report.pdf`."),
]

nb = nbformat.v4.new_notebook(cells=cells)
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
NotebookClient(nb, timeout=600, kernel_name="python3", resources={"metadata": {"path": str(ROOT / "notebooks")}}).execute()
nbformat.write(nb, OUT)
print("wrote", OUT)
