# docker build -f packaging/docker/Dockerfile -t weightswarm .
# docker run -v weightswarm:/data -p 7447:7447/udp weightswarm
FROM rust:1-bookworm AS build
WORKDIR /src
COPY . .
RUN cargo build --locked --release -p ws-cli

FROM debian:bookworm-slim
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates libvulkan1 && rm -rf /var/lib/apt/lists/* \
 && useradd --system --home /data --uid 7447 weightswarm && install -d -o weightswarm /data
COPY --from=build /src/target/release/weightswarm /usr/local/bin/
COPY --from=build /src/LICENSE /usr/share/doc/weightswarm/
USER weightswarm
ENV WEIGHTSWARM_HOME=/data
VOLUME /data
EXPOSE 7447/udp
ENTRYPOINT ["weightswarm"]
CMD ["node", "--listen", "0.0.0.0:7447"]
