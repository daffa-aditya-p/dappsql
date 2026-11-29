#!/usr/bin/env sh
# DappsQL installer
# Usage:
#   curl -fsSL https://raw.githubusercontent.com/daffa-aditya-p/dappsql/main/install.sh | sh
#   curl -fsSL https://raw.githubusercontent.com/daffa-aditya-p/dappsql/main/install.sh | sh -s -- --system
#   curl -fsSL https://raw.githubusercontent.com/daffa-aditya-p/dappsql/main/install.sh | sh -s -- --uninstall

set -eu

REPO="${DAPPSQL_REPO:-daffa-aditya-p/dappsql}"
VERSION="${DAPPSQL_VERSION:-latest}"
FROM_SOURCE="${DAPPSQL_FROM_SOURCE:-0}"
AUTO_RUSTUP="${DAPPSQL_AUTO_RUSTUP:-0}"
LOCAL_SRC="${DAPPSQL_LOCAL_SRC:-}"
UNINSTALL=0
SYSTEM_INSTALL=0
INSTALL_DIR="${DAPPSQL_INSTALL_DIR:-}"
MIN_RUST_MINOR=88

log() {
    printf '[dappsql] %s\n' "$*"
}

warn() {
    printf '[dappsql] warning: %s\n' "$*" >&2
}

err() {
    printf '[dappsql] error: %s\n' "$*" >&2
    exit 1
}

usage() {
    cat <<'EOF'
DappsQL quick installer

USAGE:
  install.sh [options]

OPTIONS:
  --dir <path>         Install binary into <path> (default: ~/.local/bin, or /usr/local/bin as root)
  --system             Install into /usr/local/bin (uses sudo if needed)
  --version <tag>      Install a specific release tag (e.g. v0.3.0; default: latest)
  --from-source        Skip prebuilt binary lookup and build from source with Cargo
  --local-src <dir>    Build from an existing local repository checkout
  --uninstall          Remove the installed dappsql binary
  -h, --help           Show this help message

ENVIRONMENT VARIABLES:
  DAPPSQL_INSTALL_DIR  Override default installation directory
  DAPPSQL_VERSION      Release tag to install (default: latest)
  DAPPSQL_FROM_SOURCE  Set to 1 to force building from source
  DAPPSQL_AUTO_RUSTUP  Set to 1 to install/update Rust automatically when building from source
EOF
}

while [ $# -gt 0 ]; do
    case "$1" in
        --dir)
            [ $# -ge 2 ] || err "--dir requires a path"
            INSTALL_DIR="$2"
            shift 2
            ;;
        --dir=*)
            INSTALL_DIR="${1#*=}"
            shift
            ;;
        --system)
            SYSTEM_INSTALL=1
            INSTALL_DIR="/usr/local/bin"
            shift
            ;;
        --version)
            [ $# -ge 2 ] || err "--version requires a tag"
            VERSION="$2"
            shift 2
            ;;
        --version=*)
            VERSION="${1#*=}"
            shift
            ;;
        --from-source)
            FROM_SOURCE=1
            shift
            ;;
        --local-src)
            [ $# -ge 2 ] || err "--local-src requires a path"
            LOCAL_SRC="$2"
            FROM_SOURCE=1
            shift 2
            ;;
        --local-src=*)
            LOCAL_SRC="${1#*=}"
            FROM_SOURCE=1
            shift
            ;;
        --uninstall)
            UNINSTALL=1
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            err "unknown option '$1' (run with --help)"
            ;;
    esac
done

if [ -z "$INSTALL_DIR" ]; then
    if [ "$(id -u)" -eq 0 ]; then
        INSTALL_DIR="/usr/local/bin"
    else
        INSTALL_DIR="${HOME}/.local/bin"
    fi
fi

TARGET_BIN="${INSTALL_DIR}/dappsql"

if [ "$UNINSTALL" -eq 1 ]; then
    if [ -f "$TARGET_BIN" ]; then
        if [ -w "$INSTALL_DIR" ]; then
            rm -f "$TARGET_BIN"
        elif command -v sudo >/dev/null 2>&1; then
            sudo rm -f "$TARGET_BIN"
        else
            err "cannot remove ${TARGET_BIN}: permission denied"
        fi
        log "removed ${TARGET_BIN}"
    else
        log "dappsql is not installed at ${TARGET_BIN}"
    fi
    exit 0
fi

detect_target() {
    os="$(uname -s)"
    arch="$(uname -m)"

    case "$os" in
        Linux)  os_part="unknown-linux-gnu" ;;
        Darwin) os_part="apple-darwin" ;;
        *)      err "unsupported operating system: ${os}" ;;
    esac

    case "$arch" in
        x86_64|amd64)  arch_part="x86_64" ;;
        aarch64|arm64) arch_part="aarch64" ;;
        *)             err "unsupported architecture: ${arch}" ;;
    esac

    printf '%s-%s' "$arch_part" "$os_part"
}

http_get() {
    url="$1"
    out="$2"
    if command -v curl >/dev/null 2>&1; then
        curl -fsSL --retry 2 --connect-timeout 10 "$url" -o "$out"
    elif command -v wget >/dev/null 2>&1; then
        wget -qO "$out" "$url"
    else
        err "neither curl nor wget is installed"
    fi
}

http_text() {
    url="$1"
    if command -v curl >/dev/null 2>&1; then
        curl -fsSL --connect-timeout 10 "$url"
    elif command -v wget >/dev/null 2>&1; then
        wget -qO- "$url"
    else
        return 1
    fi
}

verify_sha256() {
    file="$1"
    expected="$2"
    if command -v sha256sum >/dev/null 2>&1; then
        actual="$(sha256sum "$file" | awk '{print $1}')"
    elif command -v shasum >/dev/null 2>&1; then
        actual="$(shasum -a 256 "$file" | awk '{print $1}')"
    else
        warn "neither sha256sum nor shasum found; skipping checksum verification"
        return 0
    fi

    if [ "$actual" != "$expected" ]; then
        err "SHA256 checksum mismatch for ${file} (expected ${expected}, got ${actual})"
    fi
}

TMP_DIR="$(mktemp -d 2>/dev/null || mktemp -d -t dappsql-install)"
cleanup() {
    rm -rf "$TMP_DIR"
}
trap cleanup EXIT INT TERM

install_binary() {
    src_bin="$1"
    [ -f "$src_bin" ] || err "built binary not found at ${src_bin}"
    chmod 755 "$src_bin"

    if [ ! -d "$INSTALL_DIR" ]; then
        if mkdir -p "$INSTALL_DIR" 2>/dev/null; then
            :
        elif [ "$SYSTEM_INSTALL" -eq 1 ] && command -v sudo >/dev/null 2>&1; then
            sudo mkdir -p "$INSTALL_DIR"
        else
            err "cannot create directory ${INSTALL_DIR} (try --dir \"\$HOME/.local/bin\" or run with sudo)"
        fi
    fi

    if [ -w "$INSTALL_DIR" ]; then
        cp "$src_bin" "${TARGET_BIN}.tmp.$$"
        chmod 755 "${TARGET_BIN}.tmp.$$"
        mv -f "${TARGET_BIN}.tmp.$$" "$TARGET_BIN"
    elif command -v sudo >/dev/null 2>&1; then
        log "installing to ${TARGET_BIN} with sudo"
        sudo install -m 755 "$src_bin" "$TARGET_BIN"
    else
        err "cannot write to ${INSTALL_DIR}: permission denied (use --dir \"\$HOME/.local/bin\")"
    fi
}

resolve_latest_tag() {
    latest_url="https://github.com/${REPO}/releases/latest"
    resolved=""

    # Prefer web redirect (/releases/latest -> /releases/tag/<tag>) to avoid GitHub API 60/hr IP rate limits.
    if command -v curl >/dev/null 2>&1; then
        eff="$(curl -fsSL --connect-timeout 10 -o /dev/null -w '%{url_effective}' "$latest_url" 2>/dev/null || true)"
        case "$eff" in
            */releases/tag/*)
                resolved="${eff##*/releases/tag/}"
                resolved="${resolved%%\?*}"
                ;;
        esac
    elif command -v wget >/dev/null 2>&1; then
        loc="$(wget --max-redirect=0 -S "$latest_url" 2>&1 | sed -n 's/^[[:space:]]*[Ll]ocation:[[:space:]]*.*\/releases\/tag\/\([^[:space:]\r?]*\).*/\1/p' | head -n 1 || true)"
        resolved="$loc"
    fi

    if [ -n "$resolved" ]; then
        printf '%s' "$resolved"
        return 0
    fi

    # Fallback to GitHub REST API
    api_url="https://api.github.com/repos/${REPO}/releases/latest"
    json="$(http_text "$api_url" 2>/dev/null || true)"
    tag_from_api="$(printf '%s\n' "$json" | sed -n 's/.*"tag_name"[[:space:]]*:[[:space:]]*"\([^"]*\)".*/\1/p' | head -n 1)"
    if [ -n "$tag_from_api" ]; then
        printf '%s' "$tag_from_api"
        return 0
    fi
    return 1
}

try_prebuilt() {
    target="$1"
    tag="$VERSION"

    if [ "$tag" = "latest" ]; then
        tag="$(resolve_latest_tag || true)"
        if [ -z "$tag" ]; then
            return 1
        fi
    fi

    archive="dappsql-${tag}-${target}.tar.gz"
    base_url="https://github.com/${REPO}/releases/download/${tag}"
    archive_path="${TMP_DIR}/${archive}"
    sums_path="${TMP_DIR}/SHA256SUMS"

    log "checking prebuilt release ${tag} (${target})"
    if ! http_get "${base_url}/${archive}" "$archive_path" 2>/dev/null; then
        return 1
    fi

    if http_get "${base_url}/SHA256SUMS" "$sums_path" 2>/dev/null; then
        expected="$(awk -v f="$archive" '$2 == f || $2 == ("*" f) {print $1; exit}' "$sums_path")"
        if [ -n "$expected" ]; then
            verify_sha256 "$archive_path" "$expected"
            log "checksum verified (${archive})"
        fi
    fi

    tar -xzf "$archive_path" -C "$TMP_DIR"
    extracted="$(find "$TMP_DIR" -maxdepth 3 -type f -name dappsql | head -n 1)"
    [ -n "$extracted" ] || err "release archive did not contain 'dappsql' binary"

    install_binary "$extracted"
    return 0
}

check_rust_toolchain() {
    if ! command -v cargo >/dev/null 2>&1 && [ -f "${HOME}/.cargo/env" ]; then
        # shellcheck disable=SC1091
        . "${HOME}/.cargo/env"
    fi

    if ! command -v cargo >/dev/null 2>&1 || ! command -v rustc >/dev/null 2>&1; then
        if [ "$AUTO_RUSTUP" = "1" ]; then
            log "installing Rust toolchain via rustup"
            curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal
            # shellcheck disable=SC1091
            [ -f "${HOME}/.cargo/env" ] && . "${HOME}/.cargo/env"
        else
            err "Rust toolchain (rustc 1.${MIN_RUST_MINOR}+) is required to build from source.
Install Rust with:
  curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh
Or re-run with DAPPSQL_AUTO_RUSTUP=1."
        fi
    fi

    ver="$(rustc --version | awk '{print $2}')"
    major="$(printf '%s' "$ver" | cut -d. -f1)"
    minor="$(printf '%s' "$ver" | cut -d. -f2)"
    if [ "$major" -lt 1 ] || { [ "$major" -eq 1 ] && [ "$minor" -lt "$MIN_RUST_MINOR" ]; }; then
        if [ "$AUTO_RUSTUP" = "1" ] && command -v rustup >/dev/null 2>&1; then
            log "updating Rust toolchain (${ver} -> stable)"
            rustup update stable
        else
            err "rustc ${ver} is too old; DappsQL requires Rust Edition 2024 (rustc 1.${MIN_RUST_MINOR}+). Run 'rustup update stable'."
        fi
    fi
}

build_from_source() {
    check_rust_toolchain

    if [ -n "$LOCAL_SRC" ]; then
        [ -f "${LOCAL_SRC}/Cargo.toml" ] || err "no Cargo.toml found in ${LOCAL_SRC}"
        src_dir="$LOCAL_SRC"
        log "building from local source (${src_dir})"
    else
        command -v git >/dev/null 2>&1 || err "git is required to build from source"
        src_dir="${TMP_DIR}/src"
        repo_url="https://github.com/${REPO}.git"
        if [ "$VERSION" != "latest" ]; then
            log "cloning ${REPO} (${VERSION})"
            git clone --depth 1 --branch "$VERSION" "$repo_url" "$src_dir"
        else
            log "cloning ${REPO} (main)"
            git clone --depth 1 "$repo_url" "$src_dir"
        fi
    fi

    log "compiling release binary (zero external crates, this takes ~20-30s)"
    (cd "$src_dir" && cargo build --release --bin dappsql)
    install_binary "${src_dir}/target/release/dappsql"
}

TARGET="$(detect_target)"
log "detected platform: ${TARGET}"

if [ "$FROM_SOURCE" = "1" ]; then
    build_from_source
else
    if ! try_prebuilt "$TARGET"; then
        log "no prebuilt release found for ${TARGET}; falling back to source build"
        build_from_source
    fi
fi

INSTALLED_VER="$("$TARGET_BIN" --version 2>/dev/null || true)"
log "installed ${INSTALLED_VER:-dappsql} -> ${TARGET_BIN}"

case ":${PATH}:" in
    *":${INSTALL_DIR}:"*)
        ;;
    *)
        printf '\n'
        log "add ${INSTALL_DIR} to your PATH to run 'dappsql' from anywhere:"
        printf '  export PATH="%s:$PATH"\n' "$INSTALL_DIR"
        ;;
esac

printf '\n'
log "quick start:"
printf '  dappsql info\n'
printf '  dappsql repl --data ./mydb\n'
printf '  dappsql serve --host 127.0.0.1 --port 5432 --data ./mydb\n'
