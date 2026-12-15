# syntax=docker/dockerfile:1.7
# DSML model server image.
#
#   docker build -t dsml-serve .
#   docker run --rm -p 8080:8080 -v "$PWD/registry:/registry:ro" \
#     -e DSML_API_TOKEN=change-me-to-a-long-secret dsml-serve \
#     serve --root /registry --model price --host 0.0.0.0 --token-env DSML_API_TOKEN
#
# The runtime image is distroless (no shell, no package manager) and runs as a non-root user.
# For reproducible builds, pin both base images by digest (`image@sha256:...`) in your fork.

ARG RUST_VERSION=1.83
FROM rust:${RUST_VERSION}-slim-bookworm AS build
WORKDIR /src
# No third-party crates: the build needs no network access after the base image is pulled.
COPY Cargo.toml Cargo.lock ./
COPY crates ./crates
ENV SOURCE_DATE_EPOCH=0 \
    CARGO_TERM_COLOR=never
RUN cargo build --release --locked -p dsml-serve -p dsml --bins \
 && mkdir -p /out \
 && cp target/release/dsml-serve target/release/dsml /out/

FROM gcr.io/distroless/cc-debian12:nonroot
LABEL org.opencontainers.image.title="dsml-serve" \
      org.opencontainers.image.description="DSML model server: REST inference, model registry, drift monitoring, A/B and shadow deployment" \
      org.opencontainers.image.source="https://github.com/DataSpoof/DSML" \
      org.opencontainers.image.licenses="MIT"
COPY --from=build /out/dsml-serve /out/dsml /usr/local/bin/
USER nonroot:nonroot
EXPOSE 8080
ENTRYPOINT ["/usr/local/bin/dsml-serve"]
CMD ["--version"]
