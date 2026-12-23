PYTHON ?= python3
OUT ?= build
.PHONY: tables figures

tables:
	mkdir -p "$(OUT)"
	$(PYTHON) anc/cpu_table.py --accuracy > "$(OUT)/table-1.tex"
	$(PYTHON) anc/structure_table.py > "$(OUT)/table-2.tex"
	$(PYTHON) anc/cpu_table.py > "$(OUT)/table-3.tex"
	$(PYTHON) anc/cr2.py > "$(OUT)/table-4.tex"
	$(PYTHON) anc/structure_table.py --details > "$(OUT)/table-S1.tex"
	$(PYTHON) anc/cpu_table.py --reference > "$(OUT)/table-S2.tex"
	$(PYTHON) anc/cpu_table.py --svd > "$(OUT)/table-S3.tex"
	$(PYTHON) anc/cr2.py --reference > "$(OUT)/table-S4.tex"

figures:
	mkdir -p "$(OUT)"
	pdflatex -no-shell-escape -interaction=nonstopmode -halt-on-error -output-directory="$(OUT)" figures/figure1.tex
	$(PYTHON) anc/plot_cpu_scaling.py --output "$(OUT)/cpu-scaling.pdf"
	$(PYTHON) anc/cr2.py --plot "$(OUT)/cr2-convergence.pdf"
