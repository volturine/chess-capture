# Justfile for Chess Capture

default: dev

# Install all dependencies
install:
    npm install

# HTTPS dev server on port 3000 (camera needs a secure origin)
dev:
    npm run dev

# Type check
check:
    npm run check

# Unit tests
test:
    npm run test

# Full verification gate
verify: check test build

# Static production build into build/
build:
    npm run build

# Build the container image used by deployments/chess-capture (.env.prod points at this tag)
image:
    docker build -f docker/Dockerfile -t chess-capture:local .

# Build and run the local container stack on port 3700
docker:
    docker compose --project-directory . -f docker/compose.yaml up -d --build
