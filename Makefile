.PHONY: help run notebook clean

PYTHON := python

help:
	@printf "Targets:\n"
	@printf "  run       Run the Euler-Lagrange example\n"
	@printf "  notebook  Start Jupyter for the Euler-Lagrange notebook\n"
	@printf "  clean     Remove generated Python cache files\n"

run:
	cd src && $(PYTHON) example_1.py

notebook:
	cd src && $(PYTHON) -m jupyter notebook euler_lagrange.ipynb

clean:
	find src -type d -name "__pycache__" -prune -exec rm -rf {} +
