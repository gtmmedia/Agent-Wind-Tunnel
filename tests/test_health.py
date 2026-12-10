import json
import subprocess
import sysconfig
from pathlib import Path


def test_installed_health_command(tmp_path: Path) -> None:
    scripts = Path(sysconfig.get_path("scripts"))
    command = scripts / "agent-wind-tunnel-health"
    if not command.is_file():
        command = command.with_suffix(".exe")

    result = subprocess.run(
        [str(command)],
        cwd=tmp_path,
        env={},
        capture_output=True,
        text=True,
        timeout=10,
        check=True,
    )

    assert json.loads(result.stdout) == {"status": "ok"}
    assert result.stderr == ""
