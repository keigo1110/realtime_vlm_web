#!/usr/bin/env python3
"""
カメラ実況アプリ ローカルバックエンド（MLX + Gemma 4 VLM）

ブラウザUI(index.html)を配信しつつ、カメラのフレーム画像を受け取り、
Apple Silicon 上の MLX で Gemma 4（vision）を実行して実況テキストを返す。
すべて localhost 内で完結し、画像も推論結果も外部へ送信しない。

起動:
    ./run.sh
    # または直接:
    uv run --with mlx-vlm --with pillow python server.py
    # モデル / ポート指定:
    uv run --with mlx-vlm --with pillow python server.py \
        --model mlx-community/gemma-4-e4b-it-bf16 --port 8000

エンドポイント:
    GET  /            … index.html を配信
    GET  /health      … {ready, model, known_models}
    POST /narrate     … {image(dataURL), prompt, max_tokens} → SSE で実況テキストをストリーム
"""

import argparse
import base64
import io
import json
import queue
import sys
import threading
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

DEFAULT_MODEL = "mlx-community/gemma-4-e2b-it-4bit"
HERE = Path(__file__).parent.resolve()

# ローカルにありがちな Gemma 4 候補（UI 表示・参考用）
KNOWN_MODELS = [
    "mlx-community/gemma-4-e2b-it-4bit",   # 最小・最速（リアルタイム向きの既定）
    "mlx-community/gemma-4-e4b-it-bf16",   # 大きめ・高品質・低速
    "unsloth/gemma-4-E4B-it-UD-MLX-4bit",
]


class InferenceWorker(threading.Thread):
    """MLX 操作を1つのスレッドに集約するワーカー。

    MLX の GPU ストリームはスレッドローカルなため、モデルのロードと
    すべての推論を「同一スレッド」で行う必要がある。HTTP ハンドラ（別スレッド）は
    Queue 経由でジョブを投げ、結果(delta)を受け取る。1モデルなので推論は自然に直列化される。
    """

    def __init__(self, model_id):
        super().__init__(daemon=True)
        self.model_id = model_id
        self.jobs = queue.Queue()          # (instruction, pil, max_tokens, out_queue)
        self.ready = threading.Event()
        self.load_error = None

    def run(self):
        try:
            from mlx_vlm import load, stream_generate
            from mlx_vlm.prompt_utils import apply_chat_template
            from mlx_vlm.utils import load_config

            self._stream_generate = stream_generate
            self._apply_chat_template = apply_chat_template

            print(f"[engine] モデルを読み込み中: {self.model_id} …（初回はダウンロードが走る場合があります）", flush=True)
            self.model, self.processor = load(self.model_id)
            self.config = load_config(self.model_id)
            print(f"[engine] 準備完了: {self.model_id}", flush=True)
        except Exception as e:  # ロード失敗
            self.load_error = e
            self.ready.set()
            traceback.print_exc()
            return

        self.ready.set()
        while True:
            job = self.jobs.get()
            if job is None:
                break
            instruction, pil, max_tokens, out = job
            try:
                prompt = self._apply_chat_template(self.processor, self.config, instruction, num_images=1)
                for chunk in self._stream_generate(self.model, self.processor, prompt,
                                                   image=[pil], max_tokens=max_tokens):
                    out.put(("delta", getattr(chunk, "text", str(chunk))))  # text は増分
                out.put(("done", None))
            except Exception as e:
                traceback.print_exc()
                out.put(("error", str(e)))

    def submit(self, instruction, pil_image, max_tokens):
        """ジョブを投入し、(kind, value) を流す結果用 Queue を返す。"""
        out = queue.Queue()
        self.jobs.put((instruction, pil_image, max_tokens, out))
        return out


def decode_data_url(data_url):
    """'data:image/jpeg;base64,...' を PIL.Image(RGB) に変換。"""
    from PIL import Image

    b64 = data_url.split(",", 1)[1] if "," in data_url else data_url
    raw = base64.b64decode(b64)
    return Image.open(io.BytesIO(raw)).convert("RGB")


def make_handler(worker):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.0"  # SSE は接続クローズで終端（シンプル・確実）
        server_version = "RealtimeVLM/1.0"

        # ---- 共通レスポンス ----
        def _send_bytes(self, code, ctype, body=b""):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            if body:
                self.wfile.write(body)

        def _send_json(self, code, obj):
            self._send_bytes(code, "application/json; charset=utf-8",
                             json.dumps(obj, ensure_ascii=False).encode("utf-8"))

        # ---- GET ----
        def do_GET(self):
            path = self.path.split("?", 1)[0]
            if path in ("/", "/index.html"):
                f = HERE / "index.html"
                if not f.exists():
                    return self._send_bytes(404, "text/plain; charset=utf-8", "index.html が見つかりません".encode())
                return self._send_bytes(200, "text/html; charset=utf-8", f.read_bytes())
            if path == "/health":
                return self._send_json(200, {
                    "ready": worker.ready.is_set() and worker.load_error is None,
                    "model": worker.model_id,
                    "known_models": KNOWN_MODELS,
                })
            return self._send_bytes(404, "text/plain; charset=utf-8", b"not found")

        # ---- POST /narrate（SSE ストリーミング）----
        def do_POST(self):
            if self.path.split("?", 1)[0] != "/narrate":
                return self._send_bytes(404, "text/plain; charset=utf-8", b"not found")

            try:
                length = int(self.headers.get("Content-Length", 0))
                data = json.loads(self.rfile.read(length) or b"{}")
                image_url = data.get("image")
                instruction = (data.get("prompt") or
                               "Describe what you see in one short sentence.").strip()
                max_tokens = int(data.get("max_tokens", 96))
                if not image_url:
                    return self._send_json(400, {"error": "image がありません"})
                pil = decode_data_url(image_url)
            except Exception as e:
                traceback.print_exc()
                return self._send_json(400, {"error": f"リクエスト不正: {e}"})

            # SSE ヘッダ
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()

            def write_event(payload):
                self.wfile.write(b"data: " + json.dumps(payload, ensure_ascii=False).encode("utf-8") + b"\n\n")
                self.wfile.flush()

            out = worker.submit(instruction, pil, max_tokens)
            try:
                while True:
                    try:
                        kind, val = out.get(timeout=120)
                    except queue.Empty:
                        write_event({"error": "推論がタイムアウトしました"})
                        break
                    if kind == "delta":
                        if val:
                            write_event({"delta": val})
                    elif kind == "done":
                        self.wfile.write(b"data: [DONE]\n\n")
                        self.wfile.flush()
                        break
                    elif kind == "error":
                        write_event({"error": val})
                        break
            except (BrokenPipeError, ConnectionResetError):
                # クライアントが停止ボタン等で切断。ワーカーは現ジョブを完了後、次へ進む。
                pass

        # ---- ログを控えめに ----
        def log_message(self, fmt, *args):
            sys.stderr.write("  %s\n" % (fmt % args))

    return Handler


def main():
    ap = argparse.ArgumentParser(description="カメラ実況アプリ ローカルバックエンド (MLX + Gemma 4)")
    ap.add_argument("--model", default=DEFAULT_MODEL, help=f"MLX VLM モデル (既定: {DEFAULT_MODEL})")
    ap.add_argument("--port", type=int, default=8000, help="ポート (既定: 8000)")
    ap.add_argument("--host", default="127.0.0.1", help="バインドホスト (既定: 127.0.0.1)")
    args = ap.parse_args()

    worker = InferenceWorker(args.model)
    worker.start()
    worker.ready.wait()  # モデルのロード完了（または失敗）まで待つ
    if worker.load_error is not None:
        print(f"\n[fatal] モデルの読み込みに失敗しました: {worker.load_error}", file=sys.stderr)
        sys.exit(1)

    httpd = ThreadingHTTPServer((args.host, args.port), make_handler(worker))
    url = f"http://localhost:{args.port}"
    print("=" * 60)
    print("  🎥 カメラ実況アプリ（MLX + Gemma 4）")
    print("=" * 60)
    print(f"  → ブラウザで {url} を開いてください")
    print(f"  モデル: {args.model}")
    print("  停止: Ctrl+C")
    print("=" * 60, flush=True)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\n停止しました。")
    finally:
        httpd.server_close()


if __name__ == "__main__":
    main()
