# syntax=docker/dockerfile:1

# Compile on the native builder; Vite under QEMU emulation is unreliable.
FROM --platform=$BUILDPLATFORM node:24-alpine AS build

WORKDIR /app

COPY package.json package-lock.json tsconfig.json vite.config.ts ./
RUN npm ci --ignore-scripts

COPY . .
RUN npm run prepare \
	&& npm run build

# The app is fully static (adapter-static); nginx serves it as an SPA.
# The unprivileged image listens on 8080 as uid 101 and keeps its pid/cache under /tmp,
# so the container can run read-only with a /tmp tmpfs.
FROM nginxinc/nginx-unprivileged:alpine AS runtime

COPY docker/nginx.conf /etc/nginx/conf.d/default.conf
COPY --from=build /app/build /usr/share/nginx/html

EXPOSE 8080

HEALTHCHECK --interval=30s --timeout=5s --start-period=5s --retries=3 \
	CMD ["wget", "-q", "-O", "/dev/null", "http://127.0.0.1:8080/health/ready"]
