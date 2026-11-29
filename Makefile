# Build the notes. Requires TeX Live (xelatex + latexmk) and python3.
all:
	python3 tools/make-glossary.py
	latexmk main.tex
	cp build/main.pdf ATP-notes.pdf
clean:
	latexmk -C main.tex
.PHONY: all clean
