PYTHON ?= python3
JOBS ?= 4

.PHONY: data test train analysis report all
all: analysis
ifneq ($(wildcard report/report.tex),)
	$(MAKE) report
endif

data:
	$(PYTHON) download.py
	$(PYTHON) prepare.py

test: data
	$(PYTHON) test_project.py

train: test
	$(PYTHON) train.py --jobs $(JOBS)

analysis: train
	$(PYTHON) audit.py --checkpoints
	$(PYTHON) analyze.py

report:
	mkdir -p output/pdf tmp/latex
	cd report && latexmk -pdf -halt-on-error -interaction=nonstopmode -outdir=../tmp/latex report.tex
	cp tmp/latex/report.pdf output/pdf/report.pdf
