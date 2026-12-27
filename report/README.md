# VoiceRAG-Agent project report

Open `main.tex` with XeLaTeX. The document uses a single A4 column and Latin Modern fonts from TeX Live. On Overleaf, upload the source ZIP as a new project, set the main file to `main.tex` and choose XeLaTeX under Compiler.

For a local build, run these commands from this directory.

```bash
xelatex -halt-on-error main.tex
xelatex -halt-on-error main.tex
xelatex -halt-on-error main.tex
```

The final pass resolves the contents, references and PDF bookmarks. The bibliography is in `references.tex`. The package includes the figures, so compilation needs no Python environment, network access, speech recordings, private lecture files or application services.

## Figures from the literature

The archive includes three illustrations from the cited papers. Their captions identify the original figure numbers. The illustrations retain their original colors. The paper uses black text throughout.

- `figures/whisper.pdf` reproduces Figure 1 from [Radford et al. (2023)](https://proceedings.mlr.press/v202/radford23a/radford23a.pdf#page=3).
- `figures/gqa.pdf` reproduces Figure 2 from [Ainslie et al. (2023)](https://aclanthology.org/2023.emnlp-main.298.pdf#page=2) to illustrate grouped-query attention in the language model.
- `figures/vits.pdf` reproduces the inference panel of Figure 1(b) from [Kim et al. (2021)](https://proceedings.mlr.press/v139/kim21f/kim21f.pdf#page=3).

## Optional analysis

- `analysis.py` recomputes paired retrieval differences, bootstrap intervals, routing counts, citation outcomes and adapter means from the original evaluation data. Run `python report/analysis.py` from the repository root with NumPy 2.2.6. The script reads `results/` and `experiments/p5/dataset/` in the checkout. The standalone LaTeX ZIP includes only the files needed to build the report and the analysis scripts.
- `figures.py` redraws the project diagrams and charts with Python 3, Cairo, librsvg and DejaVu Sans on Linux. The three published illustrations are supplied separately. The aggregate learning curves are supplied in `training_curves.csv`. Other chart values come from the reported summaries and paired analysis.
- `figures/interface.png` is the interface capture used in the public repository. The link in Appendix A opens the video demo.

The report uses the application snapshot at commit `a56376e` and the archived experiment outputs. The author list follows the order supplied for the project.
