#!/usr/bin/env bash
# Cài mọi skill trong skills/ vào ~/.claude/skills/ (máy tính và cloud dùng chung).
# Skill đặt theo nhóm: skills/<nhóm>/<tên>/SKILL.md (vd. nhac/, phim/); vẫn nhận skills/<tên>/SKILL.md.
# Chỉ ghi đè thư mục skill do script này cài trước đó (có file .my-skills);
# skill cùng tên mày tự cài tay sẽ được giữ nguyên và báo bỏ qua.
set -euo pipefail
SRC="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/skills"
DEST="${CLAUDE_SKILLS_DIR:-$HOME/.claude/skills}"
mkdir -p "$DEST"
for dir in "$SRC"/*/ "$SRC"/*/*/; do
  dir="${dir%/}"
  name="$(basename "$dir")"
  [ -f "$dir/SKILL.md" ] || continue
  target="$DEST/$name"
  if [ -e "$target" ] && [ ! -f "$target/.my-skills" ]; then
    echo "bỏ qua $name: $target đã có và không do my-skills cài"
    continue
  fi
  rm -rf "$target"
  cp -R "$dir" "$target"
  touch "$target/.my-skills"
  echo "đã cài $name -> $target"
done
