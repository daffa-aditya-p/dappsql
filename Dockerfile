FROM rust:1-slim-bookworm AS builder

WORKDIR /src
COPY Cargo.toml Cargo.lock ./
COPY src ./src

RUN cargo build --release --bin dappsql \
    && strip /src/target/release/dappsql

FROM debian:bookworm-slim

RUN groupadd --system dappsql \
    && useradd --system --gid dappsql --home-dir /var/lib/dappsql --create-home dappsql \
    && mkdir -p /var/lib/dappsql \
    && chown -R dappsql:dappsql /var/lib/dappsql

COPY --from=builder /src/target/release/dappsql /usr/local/bin/dappsql

USER dappsql
WORKDIR /var/lib/dappsql

VOLUME ["/var/lib/dappsql"]
EXPOSE 5432
STOPSIGNAL SIGTERM

HEALTHCHECK --interval=15s --timeout=3s --start-period=5s --retries=3 \
    CMD bash -c 'exec 3<>/dev/tcp/127.0.0.1/${DAPPSQL_PORT:-5432}' || exit 1

ENTRYPOINT ["dappsql"]
CMD ["serve", "--host", "0.0.0.0", "--port", "5432", "--data", "/var/lib/dappsql"]
