.PHONY: help run clean

PYTHON := python

help:
	@printf "Targets:\n"
	@printf "  run       Run the CRRA HJB example\n"
	@printf "  clean     Remove generated Python cache files\n"

run:
	cd src && $(PYTHON) crra_hjb.py

clean:
	find src -type d -name "__pycache__" -prune -exec rm -rf {} +
