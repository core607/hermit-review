"""pytest 的公共准备：放在仓库根目录的 tests/ 下面。

app/config.py 一导入就检查 DEVOPS_ACCESS_TOKEN、MODEL_API_KEY。流水线里没有 .env.test，
这里先给假值，测试不会真的连平台、调模型。本地已经设了真值的，setdefault 不会覆盖。
"""
import os

os.environ.setdefault("ENVIRONMENT", "test")
os.environ.setdefault("DEVOPS_ACCESS_TOKEN", "fake-token-for-tests")
os.environ.setdefault("MODEL_API_KEY", "fake-key-for-tests")
os.environ.setdefault("DRY_RUN", "true")
