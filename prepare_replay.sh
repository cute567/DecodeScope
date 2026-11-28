#!/usr/bin/env bash
# Install the simulator, frozen graphs and examples that accompany this source revision.
set -euo pipefail
cd -- "$(dirname -- "$0")"
assets=(bin captures hardware examples notices)
staging=$(mktemp -d -- ".decodescope-v0.1.XXXXXXXX")
trap 'rm -rf -- "$staging"' EXIT
archive="$staging/DecodeScope-v0.1.zip"
url=https://github.com/cute567/DecodeScope/releases/download/v0.1/GQA-hardware-compare-v0.1.zip
curl --fail --location --silent --show-error --retry 2 "$url" --output "$archive"
printf '%s  %s\n' 'b6e418764ceabd8fbbf4187de78c51865ab129187862d86b6787620c0d9d4102' "$archive" | sha256sum --check
unzip -q "$archive" -d "$staging"
for dir in "${assets[@]}"; do
    if [[ ! -d "$dir" ]]; then
        mv -- "$staging/gqa-hardware-compare/$dir" "$dir"
    else
        cp -an -- "$staging/gqa-hardware-compare/$dir/." "$dir/"
    fi
done
