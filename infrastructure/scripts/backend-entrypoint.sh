#!/usr/bin/env sh
set -eu

if [ "${RUN_MIGRATIONS_ON_START:-true}" = "true" ]; then
  echo "Running Alembic database migrations..."
  alembic upgrade head
fi

exec "$@"
