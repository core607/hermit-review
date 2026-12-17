from pathlib import Path

TOOLS = Path(__file__).resolve().parent.parent / "tools"


def test_bat_matches_py():
    """think_proxy.bat 是 think_proxy.py 前面加一行启动命令的 Windows 版，改了 .py 要同步。"""
    bat = (TOOLS / "think_proxy.bat").read_bytes().decode("utf-8").replace("\r\n", "\n")
    first, rest = bat.split("\n", 1)
    assert first.startswith('@python -x "%~f0"')
    assert rest == (TOOLS / "think_proxy.py").read_text(encoding="utf-8")
