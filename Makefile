COMPOSE = docker compose
PY = $(COMPOSE) exec -T chat python -m

.PHONY: up down health seed test eval load check

up: .env
	$(if $(CONFIG),NIMBUSDESK_CONFIG=$(CONFIG)) $(COMPOSE) up --build --wait

.env:
	cp .env.example .env

health:
	$(PY) tools.health

seed:
	$(PY) app.knowledge

test:
	$(PY) tools.validate_data
	$(PY) pytest -q

eval:
	$(PY) tools.evaluate

load:
	$(PY) tools.load_test $(if $(CONCURRENCY),--concurrency $(CONCURRENCY))

check:
	$(PY) tools.score_eval reports/eval

down:
	$(COMPOSE) down
