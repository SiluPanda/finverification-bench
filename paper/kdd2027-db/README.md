# FinVerBench: KDD 2027 Datasets & Benchmarks version

This directory holds the KDD 2027 Datasets & Benchmarks track submission version of
*FinVerBench: Benchmark Validity and Calibration in Large Language Model Financial
Statement Verification* (arXiv:2605.29586v1). It is in the ACM template, with 8 content pages
followed by references and an appendix. Nothing here has been submitted.

The version was made by **cutting** the arXiv text: no sentence was reworded and no prose
was added. [`CUTS.md`](CUTS.md) lists all 100 cuts and the two floats that moved to the
appendix. To see the deletions word by word, run:

```bash
git diff --no-index --word-diff paper/arxiv-2605.29586v1/main.tex paper/kdd2027-db/main.tex
```

## Venue rules this follows

These come from the [Datasets and Benchmarks call for papers](https://kdd2027.kdd.org/datasets-and-benchmarks-track-call-for-papers/), Cycle 2.

- Abstract deadline: 18 January 2027. Paper deadline: 25 January 2027 (both AoE).
- Submissions go through OpenReview.
- Format: ACM double-column template, recommended setting `\documentclass[sigconf,review]{acmart}`.
- Length: up to 8 content pages, then references and an optional appendix with no page limit. Reviewers need not read past page 8.
- Review is single-blind: author names and affiliations are listed.
- Code and data must be available for review, for example through a GitHub link.

## Sources

| File | Origin |
|---|---|
| `../arxiv-2605.29586v1/` | The arXiv "TeX Source" link `https://arxiv.org/src/2605.29586`, downloaded 2026-12-10. It is served as `arXiv-2605.29586v1.tar.gz`, sha256 `80ac5ee811d744427d42ca40f342ac186d1c041aadd65bc5a3b68bdd53e95147`, and extracted unchanged. v1 (28 May 2026) is the only version. |
| `main.tex`, `references.bib` | Copies of the arXiv files. `main.tex` is then cut, and `references.bib` is unchanged. No figure is used any more; the figure PDFs stay in `../arxiv-2605.29586v1/figures/`. |
| `acmart.dtx`, `acmart.ins`, `ACM-Reference-Format.bst` | ACM's `acmart` v2.22 (2026/11/24), from CTAN (`macros/latex/contrib/acmart.zip`), which the package README names as the production release. ACM's own template download refused scripted requests. |
| `acmart.cls` | Generated from `acmart.dtx` by ACM's docstrip instructions (`acmart.ins`). The `.dtx`/`.ins` sources ship alongside it, as the LPPL requires. |
| `main.pdf` | Built from this directory with Tectonic 0.15 (XeTeX engine). |

## Changes that are not cuts

These are template plumbing only:

- `\documentclass[sigconf,review]{acmart}`, with `\acmConference`, `\copyrightyear` and `\acmYear` set to KDD '27 (dates and venue from the KDD site).
- Packages that acmart already loads or forbids are dropped: `geometry`, `amssymb`, `hyperref` setup, `natbib`, fonts.
- `\author` and `\email` are split, `\maketitle` follows the abstract, Acknowledgments uses the `acks` environment, and the bibliography style is `ACM-Reference-Format`.
- Wide tables use `table*`; the EDGAR API path uses `\url`; Table 5 uses `\tabcolsep` 4pt; the appendix prompt listings are set in `\small`.
- Under XeTeX only: a `\symbf` fallback for `\bm` (acmart switches to unicode-math there), and `\emergencystretch` (XeTeX has no microtype font expansion). pdfLaTeX builds use plain `bm` and are not affected.
- A `\clearpage` sits before `\end{document}`. acmart balances the last page's columns with the `balance` package, which otherwise drops floats still waiting at the end.

## Building

- **Overleaf:** upload this directory and use pdfLaTeX. The local `acmart.cls` overrides the one installed there.
- **Locally:** run `latexmk -pdf main.tex`, or `tectonic -X compile main.tex`.

The page fit was checked only with XeTeX, because no pdfLaTeX was available, so check the page count on Overleaf before submitting. The body (abstract through acknowledgments) ends on page 8, and the references begin on page 8. With looser line breaking (`\emergencystretch`) about 15 lines of page 8 are still free; with the tightest line breaking about 20 lines are free. pdfLaTeX should fall between the two.

## Before submitting

The call for papers asks for the following, but the arXiv text does not contain them, so they were not invented here:

1. **Affiliation.** The call says "author names and affiliations should be listed", but the arXiv author block has only a name and an e-mail address. Add `\affiliation{\institution{...}\country{...}}` after `\author`.
2. **Code and data link.** The call requires code and data to be available for review. The abstract says "FinVerBench and all code are publicly available" but gives no URL. The conclusion sentence that deferred the URL to the camera-ready version was cut, so a link needs adding.
3. **CCS concepts and keywords.** acmart warns that they are mandatory for papers over two pages. Generate them at <https://dl.acm.org/ccs> and add `\ccsdesc` and `\keywords` before `\maketitle`.
4. **Figures.** All nine arXiv figures were cut, because each repeats numbers given in a table or the text. If one should come back (for example the precision-recall plot, about a third of a page), an equal amount must be cut elsewhere.
