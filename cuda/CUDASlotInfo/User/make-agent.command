#!/bin/bash
set -eu
if [[ $(id -u) -eq 0 ]]; then
    echo 'Run this command as the login user. 请用登录账户运行。' >&2
    exit 1
fi
if (($# > 1)); then
    echo 'Usage: make-agent.command [output.plist]' >&2
    exit 2
fi

here=$(cd "$(dirname "$0")" && pwd -P)
name=org.geekaudio.CUDASlotInfo.plist
target=${1:-"$here/$name"}

/usr/bin/python3 - "$here/$name.in" "$target" <<'PY'
import os
from pathlib import Path
import plistlib
import sys
import tempfile

template, target = map(Path, sys.argv[1:])
agent = plistlib.loads(template.read_bytes())
home = str(Path.home())
agent["ProgramArguments"][0] = agent["ProgramArguments"][0].replace("@HOME@", home, 1)
agent["WatchPaths"] = [path.replace("@HOME@", home, 1) for path in agent["WatchPaths"]]

with tempfile.NamedTemporaryFile(dir=target.parent, prefix=".cuda-slot-agent-", delete=False) as stream:
    temporary = Path(stream.name)
    try:
        plistlib.dump(agent, stream)
        stream.close()
        temporary.chmod(0o644)
        os.replace(temporary, target)
    finally:
        temporary.unlink(missing_ok=True)
PY
plutil -lint "$target"
printf 'Generated %s\n' "$target"
