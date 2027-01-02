.PHONY: help run notebook clean

PYTHON ?= python

help:
	@printf "Targets:\n"
	@printf "  run       Run the Pontryagin maximum principle example\n"
	@printf "  notebook  Start Jupyter for the PMP notebook\n"
	@printf "  clean     Remove generated Python cache files\n"

run:
	cd src && $(PYTHON) pontryagin.py

notebook:
	cd src && $(PYTHON) -m jupyter notebook pontryagin_maximum_principle.ipynb

clean:
	find src -type d -name "__pycache__" -prune -exec rm -rf {} +
