"""只解析固定的模型回复，不调用模型。"""
import pytest

from app.review_agent.result import Review, parse_review, render_markdown


def test_忽略思考里的草稿只解析最后一次思考后的JSON():
    reply = (
        '<think>先看补丁</think>\n'
        '<think>{"summary":"草稿","findings":[]}</think>\n'
        '{"summary":"登录超时","findings":[{"title":"重试次数没有上限"}]}'
    )
    review = parse_review(reply)
    assert review.summary == "登录超时"
    assert [finding.title for finding in review.findings] == ["重试次数没有上限"]


def test_JSON缺少findings不能当成没有问题():
    with pytest.raises(ValueError, match="findings"):
        parse_review('{"summary":"评审完成"}')


def test_纯文字回复没有JSON时报错():
    with pytest.raises(ValueError, match="JSON"):
        parse_review("服务繁忙，请稍后重试。")


def test_问题列表非空但所有条目都缺少有效标题时报错():
    with pytest.raises(ValueError, match="没有有效的问题条目"):
        parse_review('{"findings":[{"file":"login.py"},{"title":"  "}]}')


def test_脚标按顺序显示提示语短提交号模型用时和评审ID():
    body = render_markdown(
        Review("评审完成"), head_sha="0123456789" * 4,
        model="qwen", duration_s=125.6, review_id="abc123",
    )
    assert body.endswith(
        "\n\n---\n\nAI 生成，仅供参考 · 提交 `012345678901` · 模型 qwen"
        " · 用时 2 分 6 秒 · 评审 ID `abc123`\n"
    )
