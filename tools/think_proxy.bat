@python -x "%~f0" %* & (if errorlevel 9009 echo Python not found. Install Python 3.9+ first. & pause) & goto :eof
# ===== 在这里填模型地址，填好保存，以后双击就直接启动；可以把整个文件发给同事 =====
UPSTREAM = ""  # 只写到域名或 IP，例如 "http://10.0.0.1:8000"
PORT = 8765  # 代理在本机 127.0.0.1 监听的端口，不是模型端口；模型端口写在上面的 UPSTREAM
# ===========================================================================

"""本地小代理：把 vLLM（没配 reasoning parser）混在 content 里的思考挪到 reasoning_content，客户端就能折叠思考。

只处理开了思考的请求（chat_template_kwargs.enable_thinking、顶层 enable_thinking 或 thinking.type=enabled）：回复里第一个 </think> 之前的文字算思考，
之后的才是正文。其他请求原样转发。只用标准库，Python 3.9+。

用法：
    python think_proxy.py http://<模型地址> [端口，默认 8765]
或者在文件开头填好 UPSTREAM 后直接双击（Windows 用同目录的 think_proxy.bat，内容就是本文件加一行启动命令）。
可选 --inspect-prompts：在本地终端检查请求中的系统指令和工具定义，不改写请求。
UPSTREAM 没填时会当场问地址，记在旁边的 think_proxy.txt 里，下次不再问。
然后把客户端里的模型地址换成 http://127.0.0.1:8765，路径照旧，例如
    http://<模型地址>/edge/v1/chat/completions  →  http://127.0.0.1:8765/edge/v1/chat/completions
"""
import json
import socket
import sys
from pathlib import Path
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit

# 模型一般在内网，不走系统代理（Windows 的 IE 代理设置 Python 也会读，走了就连不上内网）
OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))

OPEN, CLOSE = "<think>", "</think>"
SKIP_HEADERS = {"host", "content-length", "accept-encoding", "connection", "transfer-encoding"}


class Splitter:
    """逐段喂入正文，切成（思考, 正文）。标签可能被拆在两段里，所以末尾可能是半个标签的部分先扣住。"""

    def __init__(self):
        self.thinking, self.started, self.held = True, False, ""

    def feed(self, text):
        if not self.thinking:
            return "", text
        buf = self.held + text
        if not self.started:
            # 有的模板让模型自己输出 <think>，有的直接从思考正文开始；开头那个标签收全之前先扣住
            stripped = buf.lstrip()
            if OPEN.startswith(stripped):
                self.held = buf
                return "", ""
            self.started = True
            buf = stripped[len(OPEN):] if stripped.startswith(OPEN) else buf
        if CLOSE in buf:
            self.thinking, self.held = False, ""
            reasoning, content = buf.split(CLOSE, 1)
            return reasoning, content.lstrip("\n")
        keep = next((n for n in range(len(CLOSE) - 1, 0, -1) if buf.endswith(CLOSE[:n])), 0)
        self.held = buf[len(buf) - keep:] if keep else ""
        return buf[:len(buf) - keep], ""

    def flush(self):
        held, self.held = self.held, ""
        return held


def content_of(raw):
    """从一行 SSE 或一整个 JSON 回复里取出正文，只用来判断有没有 </think>。"""
    line = raw.decode("utf-8", "replace").strip()
    if line.startswith("data:"):
        line = line[5:]
    try:
        payload = json.loads(line)
    except ValueError:
        return ""
    parts = []
    for choice in payload.get("choices", []) if isinstance(payload, dict) else []:
        for key in ("delta", "message"):
            text = (choice.get(key) or {}).get("content")
            parts.append(text if isinstance(text, str) else "")
    return "".join(parts)


def note(text):
    print("  " + text, file=sys.stderr, flush=True)


def split_message(message):
    content = message.get("content")
    if isinstance(content, str) and CLOSE in content and not message.get("reasoning_content"):
        reasoning, rest = content.split(CLOSE, 1)
        message["reasoning_content"] = reasoning.replace(OPEN, "", 1).strip()
        message["content"] = rest.lstrip("\n")


def prompt_report(request):
    """只展示指令和工具声明；普通消息只显示角色、长度和测试规则标记位置。"""
    def texts(content):
        if isinstance(content, str):
            return content
        if not isinstance(content, list):
            return ""
        return "\n".join(b["text"] for b in content if isinstance(b, dict)
                         and b.get("type") in ("text", "input_text")
                         and isinstance(b.get("text"), str))

    messages = request.get("messages", request.get("input"))
    if not isinstance(messages, list):
        return None
    rows = []
    for key in ("system", "instructions"):
        if key in request:
            rows.append({"role": key, "text": texts(request[key])})
    for msg in messages:
        if not isinstance(msg, dict):
            continue
        role = msg.get("role")
        if role not in ("system", "developer", "user", "assistant", "tool", "function"):
            role = "other"
        text = texts(msg.get("content"))
        row = {"role": role, "chars": len(text), "rule_probe": "RULE_ZH_01" in text}
        if role in ("system", "developer"):
            row["text"] = text
        rows.append(row)
    tools = []
    for tool in request.get("tools") or request.get("functions") or []:
        if isinstance(tool, dict):
            fn = tool.get("function", tool)
            if isinstance(fn, dict):
                tools.append({k: fn[k] for k in ("name", "description", "parameters", "input_schema") if k in fn})
    return {"messages": rows, "tool_count": len(tools), "tools": tools}


def inspect_prompt(request):
    try:
        report = prompt_report(request)
        if report is not None:
            note(json.dumps(report, ensure_ascii=False, indent=2))
    except Exception:
        note("请求诊断失败，仍按原样转发。")


class Handler(BaseHTTPRequestHandler):
    inspect_prompts = False
    upstream = ""

    def do_GET(self):
        self.forward(None)

    def do_POST(self):
        self.forward(self.rfile.read(int(self.headers.get("Content-Length") or 0)))

    def forward(self, body):
        thinking = False
        if body:
            try:
                request = json.loads(body)
                if self.inspect_prompts:
                    inspect_prompt(request)
                kwargs = request.get("chat_template_kwargs") or {}
                switch = request.get("thinking") or {}
                thinking = bool(kwargs.get("enable_thinking") or request.get("enable_thinking")
                                or (isinstance(switch, dict) and switch.get("type") == "enabled"))
                # 只打印字段名和思考相关的开关，不打印对话内容
                note(f"请求字段：{sorted(request)}；chat_template_kwargs={kwargs}；"
                     f"enable_thinking={request.get('enable_thinking')}；thinking={switch}；"
                     f"reasoning_effort={request.get('reasoning_effort')}")
            except (ValueError, AttributeError):
                pass
        headers = {k: v for k, v in self.headers.items() if k.lower() not in SKIP_HEADERS}
        req = urllib.request.Request(self.upstream + self.path, data=body, headers=headers, method=self.command)
        try:
            resp = OPENER.open(req, timeout=900)
        except urllib.error.HTTPError as err:
            resp = err
        except OSError as err:
            note(f"连不上模型 {self.upstream}：{getattr(err, 'reason', err)}")
            self.send_error(502, f"upstream: {err}")
            return
        with resp:
            self.send_response(resp.status)
            for key, value in resp.headers.items():
                if key.lower() not in SKIP_HEADERS | {"content-encoding"}:
                    self.send_header(key, value)
            self.end_headers()
            stream = "text/event-stream" in resp.headers.get("Content-Type", "")
            if not thinking or resp.status != 200:
                size, tail, seen = 0, "", False
                for raw in resp:  # 逐行转发：流式回复不能等收完再发
                    self.wfile.write(raw)
                    size += len(raw)
                    tail = (tail + content_of(raw))[-len(CLOSE) * 2:]
                    seen = seen or CLOSE in tail
                    if not raw.strip():
                        self.wfile.flush()
                note(f"原样转发（{'开' if thinking else '没开'}思考，状态 {resp.status}，{size} 字节，"
                     f"回复里{'有' if seen else '没有'} </think>）")
            elif stream:
                reasoning, content = self.relay_stream(resp)
                note(f"流式：思考 {reasoning} 字 → reasoning_content，正文 {content} 字")
            else:
                data = resp.read()
                try:
                    payload = json.loads(data)
                    for choice in payload.get("choices", []):
                        split_message(choice.get("message") or {})
                        message = choice.get("message") or {}
                        note(f"非流式：思考 {len(message.get('reasoning_content') or '')} 字，"
                             f"正文 {len(message.get('content') or '')} 字")
                    data = json.dumps(payload, ensure_ascii=False).encode()
                except ValueError:
                    note("非流式：返回不是 JSON，原样转发")
                self.wfile.write(data)

    def relay_stream(self, resp):
        splitters, moved, kept = {}, 0, 0
        for raw in resp:
            line = raw.decode("utf-8")
            if line.startswith("data:") and line[5:].strip() not in ("", "[DONE]"):
                try:
                    chunk = json.loads(line[5:])
                except ValueError:
                    chunk = None
                if chunk is not None:
                    for choice in chunk.get("choices", []):
                        delta = choice.get("delta") or {}
                        splitter = splitters.setdefault(choice.get("index", 0), Splitter())
                        reasoning, content = splitter.feed(delta.get("content") or "")
                        if choice.get("finish_reason") or delta.get("tool_calls"):
                            # 还没见到 </think> 就结束或者要调工具：扣住的都算思考
                            reasoning += splitter.flush()
                            splitter.thinking = False
                        if "content" in delta or reasoning:
                            delta["content"] = content
                        moved, kept = moved + len(reasoning), kept + len(content)
                        if reasoning:
                            delta["reasoning_content"] = (delta.get("reasoning_content") or "") + reasoning
                    line = "data: " + json.dumps(chunk, ensure_ascii=False) + "\n"
            self.wfile.write(line.encode("utf-8"))
            if not line.strip():
                self.wfile.flush()
        return moved, kept

    def log_message(self, fmt, *args):
        sys.stderr.write("%s %s\n" % (self.log_date_time_string(), fmt % args))


def check(upstream):
    """启动时先试着连一下模型，地址或网络不对当场就能看出来。"""
    example = "例如 http://10.0.0.1:8000"
    try:
        parts = urlsplit(upstream)
        if not parts.hostname or parts.username is not None:
            raise SystemExit("UPSTREAM 只填模型的域名或 IP 和端口，" + example)
        # 方括号内的 IPv6 地址本身也有冒号，只看右括号后面的部分。
        if parts.netloc.rsplit("]", 1)[-1].count(":") > 1:
            raise SystemExit("UPSTREAM 的端口写了两遍或地址格式不对。端口只写一次，" + example)
        if parts.path not in ("", "/") or parts.query or parts.fragment:
            raise SystemExit("UPSTREAM 不要带路径或参数，只写到域名或 IP 加端口，" + example
                             + "。/edge/v1/chat/completions 等路径留在客户端。")
        host, port = parts.hostname, parts.port
        if port == 0 or parts.netloc.endswith(":"):
            raise ValueError
        if port is None:
            port = 443 if parts.scheme == "https" else 80
    except ValueError:
        raise SystemExit("UPSTREAM 地址或端口格式不对，端口应为 1 到 65535 的数字，" + example)
    try:
        socket.create_connection((host, port), timeout=5).close()
        print(f"模型地址 {host}:{port} 能连上。")
    except OSError as err:
        print(f"模型地址 {host}:{port} 连不上：{err}")
        print("检查地址和端口是否和客户端原来直连时用的一样；端口没写时 http 默认 80、https 默认 443。")


def main():
    if "--inspect-prompts" in sys.argv[1:]:
        sys.argv.remove("--inspect-prompts")
        Handler.inspect_prompts = True
        note("诊断模式：终端将显示系统指令和工具定义，可能含内部信息。请用空项目测试，勿外发。")
    remember = False
    saved = Path(__file__).with_name("think_proxy.txt")
    if len(sys.argv) > 1:
        upstream = sys.argv[1]
    elif UPSTREAM.strip():
        upstream = UPSTREAM.strip()
    elif saved.exists() and saved.read_text(encoding="utf-8").strip():
        upstream = saved.read_text(encoding="utf-8").strip()
    else:
        upstream = input("模型地址，只写到域名或 IP（例如 http://10.0.0.1:8000）：").strip()
        remember = True
    if not upstream.startswith(("http://", "https://")):
        upstream = "http://" + upstream
    Handler.upstream = upstream.rstrip("/")
    port = int(sys.argv[2]) if len(sys.argv) > 2 else PORT
    check(Handler.upstream)
    if remember:
        saved.write_text(upstream + "\n", encoding="utf-8")
        print(f"已记在 {saved}，要改地址就改这个文件或者删掉它重新输入。")
    try:
        server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    except OSError as err:
        raise SystemExit(f"端口 {port} 用不了（是不是已经开着一个了？）：{err}")
    print(f"代理已启动：http://127.0.0.1:{port} → {Handler.upstream}（关掉这个窗口就停）", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
    except (SystemExit, Exception) as err:
        # 双击运行时窗口会一闪而过，停一下让人看清报错
        if isinstance(err, SystemExit):
            print(err)
        else:
            import traceback
            traceback.print_exc()
        if len(sys.argv) < 2:
            input("按回车关闭")
        sys.exit(1)
