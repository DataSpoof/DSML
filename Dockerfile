# syntax=docker/dockerfile:1.7
# DSML model server image.
#
#   docker build -t dsml-serve .
#   docker run --rm -p 8080:8080 -v "$PWD/registry:/registry:ro" \
#     -e DSML_API_TOKEN=change-me-to-a-long-secret dsml-serve \
#     serve --root /registry --model price --host 0.0.0.0 --token-env DSML_API_TOKEN
#
# The runtime image is distroless (no shell, no package manager) and runs as a non-root user.

# Both base images are pinned by digest; Dependabot proposes updates.
FROM rust:1.100-slim-bookworm@sha256:47145dcd375f5f2a29b245a79009b5a341c6001cf42e9bff5f5e5ab9f4abf16a AS build
WORKDIR /src
# No third-party crates: the build needs no network access after the base image is pulled.
COPY Cargo.toml Cargo.lock ./
COPY crates ./crates
ENV SOURCE_DATE_EPOCH=0 \
    CARGO_TERM_COLOR=never
RUN cargo build --release --locked -p dsml-serve -p dsml --bins \
 && mkdir -p /out \
 && cp target/release/dsml-serve target/release/dsml /out/

FROM gcr.io/distroless/cc-debian12:nonroot@sha256:9dac0a79194e45a7da0158a9c6da57b217585af0786db3845d1f0ec1a0dd182f
LABEL org.opencontainers.image.title="dsml-serve" \
      org.opencontainers.image.description="DSML model server: REST inference, model registry, drift monitoring, A/B and shadow deployment" \
      org.opencontainers.image.source="https://github.com/DataSpoof/DSML" \
      org.opencontainers.image.licenses="MIT"
COPY --from=build /out/dsml-serve /out/dsml /usr/local/bin/
USER nonroot:nonroot
EXPOSE 8080
ENTRYPOINT ["/usr/local/bin/dsml-serve"]
CMD ["--version"]
