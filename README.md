# hermit-review

让 coding agent 在 PR 的完整代码里评审，而不是只看 diff。

流程：webhook → 入队后立即返回 → worker 拉仓库（部分克隆）→ 本地算 diff → agent 用只读工具读代码 → 解析 JSON → 发成 PR 评论。

现状：核心模块已在私有化 Gitee 企业版上端到端跑通（拉代码 → 评审 → 进度评论 → 结果评论），但平台适配和服务入口还没进这个仓库，接入时要自己写 webhook 和发评论的胶水代码。

## 目录

```
hermit_review/
  workspace.py      拉仓库、切到 PR 提交、算 diff、清理临时目录（令牌不落盘）
  agent.py          跑 CodeBuddy SDK：只放行 Read/Grep/Glob，路径限定在仓库目录
  prompt.py         默认提示词，规定输出 JSON 格式
  result.py         容错解析 JSON，排成 Markdown 评论
  review_queue.py   进程内队列：固定 worker、按 PR+提交去重、只评最新提交
  pipeline.py       串起来评审一个 PR（不发评论）
  progress.py       PR 上的进度评论：先占位，定期改写进度，结束改成结果
  logs.py           日志带评审 ID，按一次请求筛出完整过程
  platforms/
    base.py         平台接口：parse_event / post_comment
    gitee.py        Gitee 适配（待实现）
examples/review_once.py   本地手动评审一个 PR
tools/make_progress_bars.py  生成 assets/progress 里的进度条图片（ProgressBoard 的 bar_image 可用）
tests/                    离线测试：pip install pytest 后 python -m pytest
```

## 设计约束

- 依赖只有 Python 标准库、git（>= 2.24，用到了 --end-of-options；Ubuntu 20.04 自带的 2.25 可用）、codebuddy-agent-sdk；不依赖任何具体公司的代码，方便直接复制进别的项目。
- 模型只能用 Read、Grep、Glob，不放进 allowed_tools，每次调用都经过 can_use_tool 检查路径；Bash、Write、Edit 等全部禁用。PR 内容按不可信输入处理。
- 令牌通过 GIT_CONFIG_PARAMETERS 环境变量（效果同 git -c）注入 Authorization 头，不写进远程地址和 .git/config。
- 只允许 https/http/ssh 拉代码；分支名、提交号不能以 - 开头；仓库里的符号链接检出成普通文件，仓库里的 .codebuddy 目录直接删掉，只加载用户级配置。
- CodeBuddy CLI 对工作目录里的读操作直接放行、不经过 can_use_tool，所以**跑服务的账号的用户级配置里不要加 trustedDirectories，也不要给 Read/Grep/Glob 加 allow 规则**，否则路径限制会失效。
- 模型输出发成评论前会打断 @（防止 @ 到真人），超长截断。
- 发评论前由调用方决定是否真的发（DRY_RUN），pipeline 本身不写任何东西。

## 失败处理

- 拉代码失败抛 `GitError`，不重试（多半是令牌、地址、权限的问题，重跑也一样）。
- agent 出错或输出解析不了，会在同一个工作区里自动再跑一次（`attempts=2`）；超时和轮数用完不重试。原因记在 `ReviewOutcome.error`，日志里有具体报错和输出开头。
- 评审没出结果时，handler 要抛异常，队列才会记成失败：同一个提交之后可以重新提交，`on_failure` 也会被调用。成功评审过的提交再来会被当成重复，日志里有一行「重复或过时的请求，已跳过」。去重只记在进程内存里，重启就清空。
- `failure_comment(error)` 给出可以发到 PR 上的失败说明，只说大类（超时、格式不对、拉取代码失败……），不带具体报错。测试环境想在 PR 上直接看到原因，可以传 `detail=True`，后面会附上报错原文（可能含内部地址和路径，生产环境别开）。脚标里带评审 ID（不传 `review_id` 就取当前日志上下文里的），拿它去日志里搜就能找到这次评审。
- 评审结果末尾有一行脚标：AI 生成提示、提交、模型（传了 `model` 才有）、用时、评审 ID。

```python
async def handle(job):
    outcome = await review_pull_request(job.payload, ...)
    if outcome.review is None:
        raise ReviewIncomplete(outcome.error)
    await post_comment(job.payload, outcome.markdown)

async def on_failure(job, error):
    await post_comment(job.payload, failure_comment(error))

queue = ReviewQueue(handle, on_failure=on_failure)
```

## 进度评论

评审要几分钟，PR 页面上看不出它在跑还是卡了。`ProgressBoard` 在入队时就发一条占位评论，之后一直改写这一条：

- 可选参数 `model`：传入与评审调用相同的公开模型名，排队和进行中的评论都会显示。它不验证网关实际路由。
- 排队中：「前面还有 2 个 PR（1 个评审中，1 个等待中）」，前面每开始一个评审就更新一次。
- 评审中：后台每分钟刷新（模型长考时也照样走）。一根示意进度条（按阶段和时间推进，不代表精确进度、不会提前满格）；一句第一人称的话说它在做什么，按动作套模板（「🧪 我在看测试 `OrderTests.java`」「🔍 我在全仓库搜 `calc` 的用法」，一分半没动静就是「🤔 我在想想……」）；模型自己说了 emoji 开头的话就用它的（带「问题」「可疑」这类判断的不显示，默认提示词不要求它说）；读了几个文件、搜了几次；折叠的最近 10 步。
- 结束：改成评审结果，脚标上面附可折叠的评审足迹（Read / Grep 的完整清单；`footprint="line"` 只写一行摘要）；失败、取消也改成对应说明。
- 每次评审各用各的评论：同一个 PR 推了新提交，旧的那条改成「已取消」，新提交另发一条。
- 传 `file_url=blob_url`，文件名会变成指向本次提交的链接（`<仓库网页>/blob/<提交>/<路径>`，Gitee / GitHub 通用）。

```python
board = ProgressBoard(post, update, queue=queue)   # post(job, body) -> 评论 id；update(job, 评论 id, body)

if queue.submit(job):                 # webhook 里
    await board.enqueued(job)

progress = board.begin(job)           # handler 里
try:
    outcome = await review_pull_request(pr, ..., on_step=progress.on_step)
    if outcome.review is None:
        raise ReviewIncomplete(outcome.error)
except asyncio.CancelledError:
    await progress.cancelled()
    raise
except Exception as exc:
    await progress.finish(failure_comment(exc), footprint=False)
    raise
else:
    await progress.finish(outcome.markdown)
```

改评论失败只记日志，不影响评审；结束时改不了就退回发一条新评论，结果不丢。占位发出、改成结果都会记 INFO 日志，不用盯着页面也能知道它的状态。

## 日志

```python
from hermit_review import setup_logging
setup_logging()   # 自己配 handler 的话记得 handler.addFilter(ReviewContextFilter())
```

每条日志都带 `[评审ID PR@提交]`，评审 ID 在入队时生成（`Job.review_id`），webhook 可以把它返回给调用方，之后 `grep 评审ID` 就是这次评审的全部过程：

```
INFO [a1b2c3d4 owner/repo#12@0123456789ab] hermit_review.review_queue: 已入队，当前排队 0 个
INFO [a1b2c3d4 owner/repo#12@0123456789ab] hermit_review.workspace: 代码就绪：head=… diff=5321 字，用时 2.1s
INFO [a1b2c3d4 owner/repo#12@0123456789ab] hermit_review.agent: [第1步] 调用 Read {"file_path": "app/service.py"}
WARNING [a1b2c3d4 owner/repo#12@0123456789ab] hermit_review.agent: [第2步] 拒绝 Read {"file_path": "/etc/passwd"}：只能读取仓库目录里的文件
INFO [a1b2c3d4 owner/repo#12@0123456789ab] hermit_review.agent: agent 结束：48.3s，7 轮，调用工具 9 次，拒绝 1 次
```

INFO 只记开始/结束和每次工具调用（一行），被拒绝的调用是 WARNING。模型的思考和说的话、工具结果（预览和全文）、最终输出全文、CLI 自己的 stderr 都在 DEBUG。同样的每一步也记在 `ReviewOutcome.steps` 里（思考、说的话、工具调用、工具结果、被拒绝的调用），`on_step` 回调可以实时拿到，用来做展示页面。

## 待办

- [ ] platforms/gitee.py：解析 PR webhook（open/update）、校验签名、发评论（v5 / v8，api_base 可配以支持私有化部署）
- [ ] 其他平台：GitHub、GitLab
- [ ] service：FastAPI 入口（收 webhook → parse_event → 入队 → 202），配置全部来自环境变量，默认 DRY_RUN=true
- [ ] agent 后端可替换：CodeBuddy 之外接 Claude Code / Codex 等，统一成“给目录和提示词，返回文本”
- [ ] 拉代码前校验仓库域名白名单（目前令牌会发给 repo_url 指向的任何 https 地址，repo_url 应来自可信配置或已验签的 webhook）
- [ ] fork 来的 PR（源分支在别的仓库）
- [ ] 用真实 payload 和 PR 做 fixtures，补集成测试
- [ ] 多副本部署时的共享队列（Redis 等）
- [ ] 大 diff 的分块策略；评审结果按行内评论发布
