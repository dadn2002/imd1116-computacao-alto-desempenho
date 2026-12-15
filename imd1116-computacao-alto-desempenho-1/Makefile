CC = gcc
CFLAGS = -Wall -fopenmp
COMPILE = $(CC) $(CFLAGS) 

POTATO_Cs = $(filter-out pdf/%, $(wildcard */potato.c))
POTATO_EXEs = $(POTATO_Cs:.c=)

.PHONY: clean

all: clean compile-all pdf-generate pdf-concatenate

compile-all:
	@for src in $(POTATO_Cs); do \
		exe=$${src%.c}; \
		echo "Compilando $$src -> $$exe..."; \
		$(COMPILE) "$$src" -o "$$exe" -lm; \
	done

pdf-generate:
	@for src in $(POTATO_Cs); do \
		echo "Gerando PDF para $$src..."; \
		./generate_pdf.sh "$$src"; \
	done
	@rm -f pdf/*_image.png

pdf-concatenate:
	@echo "Concatenando todos os PDFs..."
	@pdf_list=""; \
	for src in $(POTATO_Cs); do \
		dir=$$(dirname "$$src"); \
		base=$$(basename "$$dir"); \
		base=$${base%%_*}; \
		pdf_list="$$pdf_list pdf/$$base.pdf"; \
	done; \
	pdfunite $$pdf_list pdf/concatenated.pdf
	@echo "PDF final gerado em: pdf/concatenated.pdf"

clean:
	rm -f $(POTATO_EXEs) $(wildcard */*.o) pdf/job*.pdf pdf/concatenated.pdf pdf/*_image.png
