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

research-essay.docx: REFERENCE := essay-reference.docx
research-essay.docx: DOCX_FLAGS := --lua-filter=essay-layout.lua
research-essay.docx: essay-reference.docx essay-layout.lua

research-passport.docx: REFERENCE := passport-reference.docx
research-passport.docx: DOCX_FLAGS := --lua-filter=essay-layout.lua
research-passport.docx: passport-reference.docx essay-layout.lua

%.docx: %.tex $(REFERENCE) docx-layout.lua | build
	pandoc --from=latex+raw_tex --to=docx --lua-filter=docx-layout.lua $(DOCX_FLAGS) --reference-doc=$(REFERENCE) --metadata=lang:ru-RU --fail-if-warnings -o $@ $<

build:
	mkdir -p $@
