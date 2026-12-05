#!/bin/bash
set -euo pipefail

fail() {
    printf '%s\n' "$*" >&2
    exit 1
}

usage() {
    cat <<'EOF'
Usage:
  bash ./get-models.sh [directory]
  bash ./get-models.sh --hf <owner/repository> <file.gguf> [directory]
  bash ./get-models.sh --help

With no arguments, downloads Qwen3-8B Q4_K_M and its DSpark Q8_0
draft model to ~/Models/Qwen3-8B, verifies both downloads, then converts
the drafter to Q4_0 with the quantizer included in the inference package.

The --hf form downloads one public GGUF using its SHA-256 from Hugging Face.
Downloads can be resumed by rerunning the same command.
EOF
}

sha256_file() {
    shasum -a 256 "$1" | awk '{print $1}'
}

valid_sha256() {
    [[ ${#1} == 64 && $1 != *[!0123456789abcdef]* ]]
}

valid_gguf() {
    local magic
    [[ -f $1 && ! -L $1 && -s $1 ]] || return 1
    magic=$(dd if="$1" bs=4 count=1 2>/dev/null | od -An -tx1 | tr -d ' \n')
    [[ $magic == 47475546 ]]
}

safe_directory() {
    local requested
    case $1 in
        /*) requested=$1 ;;
        *) requested=$PWD/$1 ;;
    esac
    mkdir -p "$requested" || fail "Cannot create model directory: $1"
    cd "$requested" && pwd -P
}

lock_dir=''
lock_owned=0
temporary_conversion=''
temporary_log=''
keep_log=0

cleanup() {
    local status=$?
    if [[ -n $temporary_conversion && -e $temporary_conversion ]]; then
        rm -f "$temporary_conversion"
    fi
    if [[ $keep_log == 0 && -n $temporary_log && -e $temporary_log ]]; then
        rm -f "$temporary_log"
    fi
    if [[ $lock_owned == 1 && -n $lock_dir && -d $lock_dir && ! -L $lock_dir ]]; then
        rmdir "$lock_dir" 2>/dev/null || true
    fi
    return "$status"
}

# Return the Git LFS SHA-256 and immutable commit for a public Hugging Face file.
hf_metadata() {
    /usr/bin/python3 - "$1" "$2" <<'PY'
from __future__ import print_function
import json
import re
import sys
import time
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urljoin, urlsplit
from urllib.request import Request, urlopen

repo, filename = sys.argv[1:3]
component = r"[A-Za-z0-9][A-Za-z0-9_.-]*"
if not re.match(r"^" + component + r"/" + component + r"$", repo):
    sys.exit("Invalid Hugging Face repository ID.")
if (not filename or filename.startswith("/") or
        any(part in ("", ".", "..") for part in filename.split("/")) or
        not re.match(r"^[A-Za-z0-9._/-]+$", filename) or
        not filename.lower().endswith(".gguf")):
    sys.exit("Use a relative GGUF file path containing letters, numbers, '.', '_' or '-'.")

base = "https://huggingface.co"
api_path = "/api/models/" + quote(repo, safe="/") + "/revision/main"
url = base + api_path
for attempt in range(3):
    try:
        request = Request(url, headers={"User-Agent": "Hackintosh-cuda-model-fetch/1"})
        with urlopen(request, timeout=30) as response:
            revision_data = json.loads(response.read().decode("utf-8"))
        break
    except (HTTPError, URLError, ValueError) as error:
        if attempt == 2:
            sys.exit("Could not read Hugging Face model metadata: " + str(error))
        time.sleep(attempt + 1)

revision = revision_data.get("sha", "")
if not re.match(r"^[0-9a-f]{40,64}$", revision):
    sys.exit("Hugging Face did not return a valid immutable repository revision.")

tree_url = (base + "/api/models/" + quote(repo, safe="/") + "/tree/" +
            quote(revision, safe="") + "?recursive=true&limit=1000")
next_url = tree_url
seen_pages = set()
file_sha = ""
for page in range(100):
    if next_url in seen_pages:
        sys.exit("Hugging Face metadata pagination repeated a page.")
    seen_pages.add(next_url)
    for attempt in range(3):
        try:
            request = Request(next_url, headers={"User-Agent": "Hackintosh-cuda-model-fetch/1"})
            with urlopen(request, timeout=30) as response:
                entries = json.loads(response.read().decode("utf-8"))
                link = response.headers.get("Link", "")
            break
        except (HTTPError, URLError, ValueError) as error:
            if attempt == 2:
                sys.exit("Could not read the Hugging Face file list: " + str(error))
            time.sleep(attempt + 1)
    if not isinstance(entries, list):
        sys.exit("Hugging Face returned an invalid file list.")
    for entry in entries:
        if entry.get("path") == filename and entry.get("type") == "file":
            file_sha = entry.get("lfs", {}).get("oid", "")
            break
    if file_sha:
        break
    next_url = ""
    match = re.search(r'<([^>]+)>\s*;\s*rel="?next"?', link)
    if match:
        candidate = urljoin(next_url or tree_url, match.group(1))
        parsed = urlsplit(candidate)
        if parsed.scheme != "https" or parsed.netloc != "huggingface.co" or not parsed.path.startswith("/api/models/"):
            sys.exit("Hugging Face returned an unexpected pagination URL.")
        next_url = candidate
    if not next_url:
        break

if not re.match(r"^[0-9a-f]{64}$", file_sha):
    sys.exit("That GGUF was not found as a SHA-256 tracked Git LFS file.")
print(revision)
print(file_sha)
PY
}

fetch_file() {
    local url=$1 destination=$2 expected_sha=$3 name partial actual
    name=${destination##*/}
    valid_sha256 "$expected_sha" || fail "Missing or invalid SHA-256 for $name."

    [[ ! -L $destination ]] || fail "Refusing to replace a symbolic link: $destination"
    if [[ -e $destination ]]; then
        [[ -f $destination ]] || fail "Refusing to replace a non-file: $destination"
        actual=$(sha256_file "$destination")
        if [[ $actual == "$expected_sha" ]]; then
            printf 'verified  %s\n' "$name"
            return
        fi
        fail "The existing file has a different SHA-256. Move it yourself before downloading: $destination"
    fi

    partial="$destination.part"
    [[ ! -L $partial ]] || fail "Refusing to follow a symbolic link: $partial"
    if [[ -e $partial && ! -f $partial ]]; then
        fail "Refusing to use a non-file download checkpoint: $partial"
    fi
    if [[ -f $partial && $(sha256_file "$partial") == "$expected_sha" ]]; then
        mv -n "$partial" "$destination"
        [[ ! -e $partial ]] || fail "The destination appeared during download; kept $partial."
        printf 'verified  %s\n' "$name"
        return
    fi

    printf 'download  %s\n' "$name"
    curl --fail --location --retry 5 --retry-delay 2 --continue-at - \
        --output "$partial" "$url" ||
        fail "Download interrupted. Run the same command to resume: $partial"
    actual=$(sha256_file "$partial")
    [[ $actual == "$expected_sha" ]] ||
        fail "SHA-256 mismatch for $name. The partial file was kept at $partial."
    valid_gguf "$partial" || fail "The downloaded file does not have a GGUF header: $partial"
    mv -n "$partial" "$destination"
    [[ ! -e $partial ]] || fail "The destination appeared during download; kept $partial."
    printf 'verified  %s\n' "$name"
}

case ${1:-} in
    --help|-h)
        [[ $# == 1 ]] || fail 'Unexpected arguments after --help.'
        usage
        exit 0
        ;;
    --hf)
        [[ $# -ge 3 && $# -le 4 ]] || { usage >&2; exit 2; }
        repo=$2
        file=$3
        dir=${4:-"$HOME/Models"}
        ;;
    *)
        [[ $# -le 1 ]] || { usage >&2; exit 2; }
        repo=''
        file=''
        dir=${1:-"$HOME/Models/Qwen3-8B"}
        ;;
esac

[[ -n $dir ]] || fail 'The model directory must not be empty.'
dir=$(safe_directory "$dir")
lock_dir="$dir/.hackintosh-cuda-models.lock"
mkdir "$lock_dir" 2>/dev/null ||
    fail "Another model download holds $lock_dir. If no download is running, remove that empty lock directory."
lock_owned=1
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

if [[ -n $repo ]]; then
    metadata=$(hf_metadata "$repo" "$file") || fail 'Could not verify Hugging Face model metadata.'
    revision=$(printf '%s\n' "$metadata" | sed -n '1p')
    expected_sha=$(printf '%s\n' "$metadata" | sed -n '2p')
    valid_sha256 "$expected_sha" || fail 'Hugging Face did not provide a valid file SHA-256.'
    destination="$dir/${file##*/}"
    download_url="https://huggingface.co/$repo/resolve/$revision/$file"
    fetch_file "$download_url" "$destination" "$expected_sha"
    printf '\nModel saved at %s\n' "$destination"
    printf 'Run:\n  ./llama-infer -m %q -ngl 99 -p %q -n 128\n' \
        "$destination" 'Hello'
    printf '  ./llama-infer-fast -m %q -p %q -n 128\n' "$destination" 'Hello'
    exit 0
fi

model="$dir/Qwen3-8B-Q4_K_M.gguf"
drafter="$dir/Qwen3-8B-DSpark-Q4_0.gguf"
draft_source="$dir/Qwen3-8B-DSpark-Q8_0.gguf"
fetch_file \
    'https://huggingface.co/Qwen/Qwen3-8B-GGUF/resolve/7c41481f57cb95916b40956ab2f0b139b296d974/Qwen3-8B-Q4_K_M.gguf' \
    "$model" d98cdcbd03e17ce47681435b5150e34c1417f50b5c0019dd560e4882c5745785

if [[ -e $drafter || -L $drafter ]]; then
    [[ ! -L $drafter && -f $drafter ]] || fail "Refusing to replace a non-file drafter: $drafter"
    valid_gguf "$drafter" || fail "The existing drafter is not a valid GGUF file: $drafter"
    printf 'using     %s\n' "${drafter##*/}"
else
    fetch_file \
        'https://huggingface.co/Anbeeld/Qwen3-8B-DSpark-GGUF/resolve/8586e87d8ca791bf92ce6397a56187a6caba6111/Qwen3-8B-DSpark-Q8_0.gguf' \
        "$draft_source" 8dd56f3a56ddc43bbad7054635539d9a4dfafca40f8e7b517b5b55da60245ef1

    root=$(cd "$(dirname "$0")" && pwd -P)
    quantizer="$root/bin/speculative/llama-quantize"
    [[ -x $quantizer ]] || fail "The package quantizer is missing: $quantizer"

    temporary_conversion=$(mktemp "$dir/.Qwen3-8B-DSpark-Q4_0.XXXXXX") ||
        fail "Cannot create a temporary drafter in $dir"
    temporary_log=$(mktemp "$dir/.llama-quantize.XXXXXX") ||
        fail "Cannot create a quantizer log in $dir"
    if ! (
        unset DYLD_FALLBACK_LIBRARY_PATH DYLD_INSERT_LIBRARIES
        export DYLD_LIBRARY_PATH="$(dirname "$quantizer"):$root/bin"
        exec "$quantizer" --allow-requantize "$draft_source" "$temporary_conversion" Q4_0
    ) >"$temporary_log" 2>&1; then
        keep_log=1
        printf 'DSpark conversion failed. Log: %s\n' "$temporary_log" >&2
        exit 1
    fi
    valid_gguf "$temporary_conversion" || {
        keep_log=1
        printf 'The quantizer output is not a valid GGUF file. Log: %s\n' "$temporary_log" >&2
        exit 1
    }
    [[ ! -e $drafter && ! -L $drafter ]] ||
        fail "The drafter destination appeared during conversion."
    mv -n "$temporary_conversion" "$drafter"
    [[ ! -e $temporary_conversion ]] ||
        fail "The drafter destination appeared during conversion."
    temporary_conversion=''
    rm -f "$temporary_log"
    temporary_log=''
    printf 'converted %s\n' "${drafter##*/}"
fi

printf '\nModels are in %s\n' "$dir"
printf 'Run:\n  ./llama-infer-fast -m %q -md %q -p %q -n 256\n' \
    "$model" "$drafter" 'Explain how a CPU cache works.'
printf 'The verified Q8_0 source model is kept at %s\n' "$draft_source"
