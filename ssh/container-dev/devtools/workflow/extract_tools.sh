#!/usr/bin/env bash
set -euo pipefail

# Internal extraction helper; the Python workflow owns CLI and remote dispatch.
# Extract platform archives and install supplied binaries, preserving unrelated files.
code_dir=$(CDPATH= cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
(($# >= 1)) || { echo 'error: expected platform data directory' >&2; exit 2; }
script_dir=$(CDPATH= cd -- "$1" && pwd)
shift
cd -- "$script_dir"

command -v tar >/dev/null || { echo "error: tar is required" >&2; exit 1; }
command -v gzip >/dev/null || { echo "error: gzip is required" >&2; exit 1; }
shopt -s nullglob
archives=(*.tar *.tar.gz *.tgz *.tar.xz *.tar.bz2 *.tar.zst)
gzip_archives=()
for archive in *.gz; do
    [[ $archive == *.tar.gz ]] || gzip_archives+=("$archive")
done

if ((${#archives[@]} == 0 && ${#gzip_archives[@]} == 0)); then
    echo 'No supported archives found.'
fi

for archive in "${archives[@]}"; do
    for older in "$@"; do
        if [[ $archive == "$older" ]]; then
            printf 'skip %s (superseded archive)\n' "$archive"
            continue 2
        fi
    done
    if [[ $archive == bindfs-*.tar.gz ]]; then
        printf 'skip %s (bindfs is distributed as a binary)\n' "$archive"
        continue
    fi
    printf 'extract %s\n' "$archive"
    destination=$script_dir
    case $archive in
        gh-linux-arm64.tar.gz)
            mkdir -p bin
            (
                gh_tmp=$(mktemp bin/.gh.XXXXXX)
                trap 'rm -f -- "$gh_tmp"' EXIT
                env -u TAR_OPTIONS tar --extract --to-stdout --file="$archive" \
                    --wildcards --no-wildcards-match-slash -- 'gh_*_linux_arm64/bin/gh' > "$gh_tmp"
                chmod 755 -- "$gh_tmp"
                mv -fT -- "$gh_tmp" bin/gh
            )
            continue
            ;;
        fzf-*-linux_arm64.tar.gz)
            version=${archive#fzf-}
            version=${version%-linux_arm64.tar.gz}
            support="$script_dir/fzf-${version}-support"
            for script in fzf-preview.sh fzf-tmux; do
                [[ -f $support/$script ]] || { echo "error: missing $support/$script" >&2; exit 1; }
            done
            destination="$HOME/plugged/fzf/bin"
            mkdir -p "$destination"
            ;;
    esac
    # 工具解压默认覆盖同名文件，保留已有目录的权限和时间，不恢复归档所有者，并忽略 `TAR_OPTIONS`（避免 `--keep-old-files` 阻止更新）。
    # 目标目录必须对执行用户可写；不会自动 sudo 或修正 root 所有的目录。解压会保留目标中的额外文件
    # 不应与正在使用这些工具的任务同时执行。
    env -u TAR_OPTIONS tar --extract --file="$archive" --directory="$destination" \
        --no-overwrite-dir --no-same-owner --no-same-permissions
    case $archive in
        fzf-*-linux_arm64.tar.gz)
            cp -- "$support/fzf-preview.sh" "$support/fzf-tmux" "$destination/"
            chmod +x -- "$destination/fzf" "$destination/fzf-preview.sh" "$destination/fzf-tmux"
            ;;
    esac
done

for archive in "${gzip_archives[@]}"; do
    [[ $archive != tree-sitter-linux-arm64.gz ]] || continue # Installed by binaries.py.
    printf 'extract %s\n' "$archive"
    gzip -dc -- "$archive" > "${archive%.gz}"
done

if [[ -f bindfs ]]; then
    bindfs_dir="$HOME/.local/bin"
    mkdir -p -- "$bindfs_dir"
    (
        bindfs_tmp=$(mktemp -- "$bindfs_dir/.bindfs.XXXXXX")
        trap 'rm -f -- "$bindfs_tmp"' EXIT
        cp -- bindfs "$bindfs_tmp"
        chmod 755 -- "$bindfs_tmp"
        mv -fT -- "$bindfs_tmp" "$bindfs_dir/bindfs"
    )
    printf 'install %s\n' "$bindfs_dir/bindfs"
fi

# Source the repository template, never management code from the resource directory.
bashrc="$HOME/.bashrc"
printf -v source_line '[[ ! -f %q ]] || source %q' "$code_dir/openeuler24.03-lts-aarch64/bashrc" "$code_dir/openeuler24.03-lts-aarch64/bashrc"
if [[ -f $bashrc ]] && grep -Fqx -- "$source_line" "$bashrc"; then
    printf 'skip %s (repository bashrc already configured)\n' "$bashrc"
else
    printf '\n%s\n' "$source_line" >> "$bashrc"
    printf 'updated %s; run: source ~/.bashrc\n' "$bashrc"
fi
