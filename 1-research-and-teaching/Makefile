.DEFAULT_GOAL := docs
export PATH := /Library/TeX/texbin:$(PATH)

SOURCES := $(wildcard *.tex)
PDFS := $(SOURCES:%.tex=%.pdf)
DOCXS := $(SOURCES:%.tex=%.docx)
REFERENCE ?= ../diploma/docs/reference.docx

.PHONY: docs pdf docx
docs: pdf docx
pdf: $(PDFS)
docx: $(DOCXS)

%.pdf: %.tex | build
	latexmk -xelatex -interaction=nonstopmode -halt-on-error -outdir=build $<
	cp build/$@ $@

%.docx: %.tex $(REFERENCE) docx-layout.lua | build
	pandoc --from=latex+raw_tex --to=docx --lua-filter=docx-layout.lua --reference-doc=$(REFERENCE) --metadata=lang:ru-RU --fail-if-warnings -o $@ $<

build:
	mkdir -p $@
