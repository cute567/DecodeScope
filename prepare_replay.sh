#!/usr/bin/env bash
# Install the simulator, frozen graphs and examples that accompany this source revision.
set -euo pipefail
cd -- "$(dirname -- "$0")"
assets=(bin captures hardware examples notices)
staging=$(mktemp -d -- ".decodescope-v0.1.XXXXXXXX")
trap 'rm -rf -- "$staging"' EXIT
archive="$staging/DecodeScope-v0.1.zip"
url=https://github.com/cute567/DecodeScope/releases/download/v0.1/DecodeScope-v0.1-linux-x86_64.zip
curl --fail --location --silent --show-error --retry 2 "$url" --output "$archive"
printf '%s  %s\n' '9b245c93b33f3c0b66d8bf50de61c1f578fa21871e1087758449e43ce075990b' "$archive" | sha256sum --check
unzip -q "$archive" -d "$staging"
for dir in "${assets[@]}"; do
    if [[ ! -d "$dir" ]]; then
        mv -- "$staging/gqa-hardware-compare/$dir" "$dir"
    else
        cp -an -- "$staging/gqa-hardware-compare/$dir/." "$dir/"
    fi
done
