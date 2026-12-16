"""webhook 解析：Gitee 推过来的 JSON → PullRequest。"""
from app.main import parse_pull_request


def make_payload(**pr_fields):
    pr = {
        "number": 6,
        "title": "修复登录超时",
        "body": "把超时从 5 秒改成 30 秒",
        "head": {"ref": "feature/login", "sha": "a" * 40},
        "base": {"ref": "master"},
    }
    pr.update(pr_fields)
    return {
        "action": "open",
        "pull_request": pr,
        "repository": {"path_with_namespace": "team/demo", "git_http_url": "http://git.example/team/demo.git"},
        "project": {"id": 12},
    }


def test_完整的请求能解析出所有字段():
    pr = parse_pull_request(make_payload())
    assert pr is not None
    assert pr.key == "team/demo#6"
    assert pr.number == "6"
    assert pr.project_id == "12"
    assert pr.repo_url == "http://git.example/team/demo.git"
    assert pr.source_branch == "feature/login"
    assert pr.target_branch == "master"
    assert pr.head_sha == "a" * 40
    assert pr.title == "修复登录超时"


def test_PR描述要传给模型():
    # 2026-12-16 踩过的坑：漏传 description，模型一直以为描述是空的
    assert parse_pull_request(make_payload()).description == "把超时从 5 秒改成 30 秒"


def test_没写描述时是空字符串():
    assert parse_pull_request(make_payload(body=None)).description == ""


def test_缺少提交号就不评审():
    assert parse_pull_request(make_payload(head={"ref": "feature/login"})) is None


def test_缺少PR编号就不评审():
    assert parse_pull_request(make_payload(number=None)) is None
