.PHONY: up down migrate run worker check

up:
	docker compose up -d

down:
	docker compose down

migrate:
	python manage.py migrate

run:
	python manage.py runserver

worker:
	python manage.py run_worker

check:
	python manage.py check
