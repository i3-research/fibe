Scripts that draw the FIBE 1.1 README diagrams (plain SVG, no dependencies; `svgkit.py` is shared with FIBE 2):

    cd docs/figure_source
    python fig_workflow.py ../fibe_workflow.svg
    python fig_voting.py ../fibe_voting.svg

`fig_voting.py` computes the worked example with the same voting rules as `fibe_functions.py`.
Edit the text in the scripts and rerun when the code changes. `figure/figure_v2.png` (the nested-fold schematic) is
the original FIBE figure and is kept as it is.
