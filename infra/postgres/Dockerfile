FROM postgres:19.0@sha256:4ea94de574c17f0372722806c949757050fbb1cd7648410fe45d6bba275cc00e
RUN apt-get update && apt-get install -y --no-install-recommends build-essential git postgresql-server-dev-19 ca-certificates \
    && git clone --branch v0.8.7 --depth 1 https://github.com/pgvector/pgvector.git /tmp/pgvector \
    && test "$(git -C /tmp/pgvector rev-parse HEAD)" = f37c13f68b57d2c3472b2214fbcff699d6d34876 \
    && make -C /tmp/pgvector OPTFLAGS="" \
    && make -C /tmp/pgvector install
