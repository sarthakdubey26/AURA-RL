# AURA-RL manuscript and experiment artifacts

The latest manuscript source corresponds to the five-page, December 10, 2026 academic report. The report was compiled using the official AAAI 2027 style in Overleaf. The source retains its contribution disclosure.

To compile, obtain the official AAAI 2027 author kit at https://aaai.org/wp-content/uploads/2026/05/AuthorKit27.zip and place aaai2027.sty and aaai2027.bst beside paper.tex. Create report/figures/ and copy outcomes.png, learning.png, actions.png, trajectory.png from the results directory. Run pdflatex paper.tex twice or compile with Overleaf.

The original complete code and results ZIP and the latest five-page PDF are separate artifacts. No original binary files have been transferred in this commit. SHA-256 checksums:
- AURA_RL_Code_and_Results.zip: 590d92cd39bf8ffd0294987762ac13d96f5fcb62dbd8055fd3c7188b126abec0
- Latest five-page report PDF: 9220d8caf902bcfad76ccad736265e3595a6e6663f43388403bef34afd7b721f

Raw episode records, replay CSV, six trained state dictionaries, figures and the compiled paper must be copied from the original submission files to complete the archive. Do not substitute newly generated results for the original saved pilot without identifying the new run.
