#!/usr/bin/env bash
# Full cross-language interop check.
#
#   1. JVM encodes + signs a watermark (writes tests/fixtures/interop/out/)
#   2. JVM suite runs (includes Python-fixture -> Kotlin decode tests)
#   3. Python extracts the JVM artifact and verifies its signature offline
set -euo pipefail
cd "$(dirname "$0")/.."

GRADLE="${GRADLE:-$HOME/.gradle/wrapper/dists/gradle-8.9-bin/90cnw93cvbtalezasaz0blq0a/gradle-8.9/bin/gradle}"

echo "== 1+2. gradle :wm-algorithm:test (writes the export artifact) =="
(cd android && "$GRADLE" :wm-algorithm:test --console=plain)

echo "== 3. python verifies the kotlin artifact =="
.venv/bin/python -m pytest tests/interoperability -v

echo "interop OK: kotlin encode/sign <-> python decode/verify"
