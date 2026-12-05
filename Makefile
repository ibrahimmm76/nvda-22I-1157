# Single-command entry points. `make test` / `make train` run inside the deployment image.
COMPOSE ?= docker compose

.PHONY: up down logs ps test test-local train export-evidence mock-up

up:            ## build and start everything (mode from .env)
	$(COMPOSE) up --build -d

down:          ## stop, keep named volumes
	$(COMPOSE) down

logs:
	$(COMPOSE) logs -f --tail=100 app

ps:
	$(COMPOSE) ps

test:          ## run the pytest suite inside the app image
	$(COMPOSE) run --rm --no-deps -T app python -m pytest -q

test-local:    ## run tests on the host (needs requirements-dev.txt)
	PYTHONPATH=src python -m pytest -q

train:         ## retrain on currently visible data (dev CSV offline, API history in replay) + gate
	$(COMPOSE) exec -T app python -m nvda.train --reason manual_train

export-evidence: ## copy runtime evidence + registry from the volumes into ./evidence/runtime
	mkdir -p evidence/runtime
	$(COMPOSE) cp app:/evidence/. evidence/runtime/
	$(COMPOSE) cp app:/state/registry.json evidence/runtime/registry.json

mock-up:       ## local replay rehearsal against the mock instructor API
	$(COMPOSE) --profile mock up --build -d
