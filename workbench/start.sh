#!/bin/sh
set -eu
studio_dir=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
studio_python=${SEE_HER_PYTHON:-"$studio_dir/.venv/bin/python"}
if [ ! -x "$studio_python" ]; then
    printf '%s\n' '找不到 Python 环境。请查看 README，或设置 SEE_HER_PYTHON。' >&2
    exit 1
fi
cd "$studio_dir"
exec "$studio_python" -u studio.py
