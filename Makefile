PYTHON ?= python3
VENV ?= .venv
VENV_PYTHON := $(VENV)/bin/python

.PHONY: venv install refresh doctor clean-wheelhouse clean-venv reinstall

venv:
	$(PYTHON) -m venv $(VENV)

install:
	pipi

offline-install:
	$(VENV)/bin/python -m pip install --no-index \
		--find-links $$HOME/.local/pip/wheelhouse \
		-r requirements.txt

upgrade-pip:
	./$(VENV)/bin/python -m pip install --upgrade pip --timeout 60

refresh:
	pipi-refresh

doctor:
	pipi-doctor

clean-wheelhouse:
	pipi-clean

clean-venv:
	rm -rf $(VENV)

reinstall: clean-venv venv install
