#!/bin/sh
# Fetch the official FITQ 2.0 conformance vectors (vectors_v2) from
# Morrowmake/fitq into target/fitq-vectors. Set FITQ_VECTORS to the result
# when running the integration tests:
#
#   scripts/fetch_vectors.sh
#   FITQ_VECTORS=$PWD/target/fitq-vectors/vectors_v2 cargo test --release
set -e
cd "$(dirname "$0")/.."
mkdir -p target
if [ ! -d target/fitq-vectors/.git ]; then
    git clone --depth 1 https://github.com/Morrowmake/fitq.git target/fitq-vectors
fi
 echo "FITQ_VECTORS=$PWD/target/fitq-vectors/vectors_v2"
