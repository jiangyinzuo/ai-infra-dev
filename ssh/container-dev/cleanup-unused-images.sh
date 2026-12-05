#!/usr/bin/env bash
# remove-images.sh
# 删除所有本地 Docker 镜像，跳过被容器引用的镜像
#
# 用法:
#   ./cleanup-unused-images.sh          # 默认 DRY-RUN，只预览
#   ./cleanup-unused-images.sh --yes    # 实际删除（-y 也可）
#   ./cleanup-unused-images.sh --help   # 查看帮助

set -uo pipefail

DRY_RUN=1

while [ $# -gt 0 ]; do
  case "$1" in
    -y|--yes|--force|--apply)
      DRY_RUN=0
      shift
      ;;
    -n|--dry-run)
      DRY_RUN=1
      shift
      ;;
    -h|--help)
      sed -n '2,10p' "$0" | sed 's/^# \{0,1\}//'
      exit 0
      ;;
    *)
      echo "未知参数: $1" >&2
      echo "用法: $0 [--yes]   （默认 dry-run）" >&2
      exit 2
      ;;
  esac
done

if [ "$DRY_RUN" -eq 1 ]; then
  echo "==> DRY-RUN 模式，只显示不删除。确认无误后加 --yes 执行。"
else
  echo "==> 实际删除模式"
fi

# 1. 收集被容器引用的镜像 ID（运行中 + 已停止）
#    只想跳过运行中的容器，把 docker ps -aq 改成 docker ps -q
if [ -n "$(docker ps -aq)" ]; then
  used_images=$(docker ps -aq | xargs docker inspect --format '{{.Image}}' 2>/dev/null | sort -u)
else
  used_images=""
fi

# 2. 收集所有本地镜像的完整 ID（去重）
all_images=$(docker image ls --no-trunc -q | sort -u)

if [ -z "$all_images" ]; then
  echo "没有本地镜像。"
  exit 0
fi

skipped=0
removed=0
failed=0

for img in $all_images; do
  if [ -n "$used_images" ] && printf '%s\n' "$used_images" | grep -qxF "$img"; then
    echo "跳过（被容器使用）: $img"
    skipped=$((skipped + 1))
    continue
  fi

  if [ "$DRY_RUN" -eq 1 ]; then
    echo "将删除: $img"
    removed=$((removed + 1))
    continue
  fi

  # -f 用于处理同一镜像 ID 有多个 tag 的情况；
  # 被容器引用的镜像已在上面跳过，运行中容器使用的镜像 Docker 也会拒绝删除。
  if docker rmi -f "$img" >/dev/null 2>&1; then
    echo "已删除: $img"
    removed=$((removed + 1))
  else
    echo "删除失败: $img"
    failed=$((failed + 1))
  fi
done

echo
if [ "$DRY_RUN" -eq 1 ]; then
  echo "预览完成：将删除 ${removed} 个，跳过 ${skipped} 个。"
  echo "确认后执行: $0 --yes"
else
  echo "完成：删除 ${removed} 个，跳过 ${skipped} 个，失败 ${failed} 个。"
fi
