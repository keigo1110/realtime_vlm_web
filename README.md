# 🎥 カメラ実況アプリ（ローカル Gemma 4 / MLX）

PCのWebカメラ映像を数秒ごとに切り取り、**この Mac 内で動く Gemma 4（VLM）** に渡して
「いま写っているもの」を **音声で実況**（＋画面にテキスト表示）するWebアプリです。

- **完全ローカル**: 画像も推論結果も外部に送信しません。APIキー不要。
- **既存の MLX Gemma 4 をそのまま利用**（Apple Silicon ネイティブ実行で高速）。
- 実況の **言語・文体・間隔** をUIで切り替え可能。

> M5 Max での実測: 画像1枚あたり **first-token ≈ 0.2–0.3秒 / 短文実況 ≈ 0.15–2秒**。

---

## アーキテクチャ

```
 ┌──────────── ブラウザ (index.html) ────────────┐        ┌──── server.py (Python) ────┐
 │ カメラ → <canvas>でフレーム切取 → JPEG(dataURL) │  POST  │  /narrate (SSE)            │
 │                                                │ ─────► │   └ InferenceWorker(1スレ) │
 │ 実況テキスト表示 ◄── SSEストリーム ◄──────────── │ ◄───── │       └ MLX + Gemma 4 VLM   │
 │ Web Speech API で音声読み上げ                   │        │  / , /health も配信        │
 └────────────────────────────────────────────────┘        └────────────────────────────┘
                         すべて localhost 内・外部送信なし
```

- ブラウザUIは `server.py` が同一オリジンで配信するため、CORS/COOP/COEP 等の面倒な設定は不要。
- MLX の GPU ストリームはスレッドローカルなため、**モデルのロードと推論を専用の単一ワーカースレッド**に
  集約しています（HTTPハンドラは Queue 経由でやり取り）。これがないと
  `There is no Stream(gpu, 1) in current thread.` エラーになります。

---

## 動作要件

| 項目 | 要件 |
|---|---|
| マシン | **Apple Silicon Mac**（MLX 利用）。メモリは利用モデル次第（e2b-4bit で実測ピーク約4.3GB） |
| ブラウザ | カメラ対応の最新ブラウザ（Chrome / Safari / Edge 等） |
| ランタイム | [`uv`](https://docs.astral.sh/uv/)（依存の `mlx-vlm` / `pillow` を自動解決） |
| モデル | MLX 形式の Gemma 4（下記） |

---

## モデル

既定で **`mlx-community/gemma-4-e2b-it-4bit`**（最小・最速・リアルタイム向き）を使用します。
Hugging Face のキャッシュに無ければ初回起動時に自動ダウンロードされます。

`--model` で切り替え可能（ローカルにある例）:

| モデル | 特徴 |
|---|---|
| `mlx-community/gemma-4-e2b-it-4bit` | 最小・最速（**既定**） |
| `mlx-community/gemma-4-e4b-it-bf16` | 大きめ・高品質・低速 |
| `unsloth/gemma-4-E4B-it-UD-MLX-4bit` | E4B 4bit |

---

## 起動方法

```bash
cd realtime_vlm
./run.sh
```

初回はモデルのロード（数秒〜）後、次のように表示されます:

```
  → ブラウザで http://localhost:8000 を開いてください
  モデル: mlx-community/gemma-4-e2b-it-4bit
```

ブラウザで <http://localhost:8000> を開き、`カメラ開始 → 実況開始`。

### オプション

```bash
./run.sh --model mlx-community/gemma-4-e4b-it-bf16   # モデル変更
./run.sh --port 8080                                # ポート変更
# run.sh を使わず直接:
uv run --with mlx-vlm --with pillow python server.py
```

---

## 使い方

1. **カメラ開始** … カメラ権限を許可
2. **実況開始** … 数秒ごとに自動で実況。`いま実況（1回）` で単発も可能
3. **言語・文体** … 日本語（短く／詳しく／実況風）・English を切替（次フレームから即反映）
4. **実況間隔** … 1〜6秒で調整
5. **音声 ON/OFF** … Web Speech API（`SpeechSynthesis`）で読み上げ
6. **詳細設定** … 最大トークン数・キャプチャ解像度

---

## 設計上のポイント

- **キューを溜めない**: クライアント側で `isProcessing` ガード＋「1フレームの推論完了後に次を投げる」
  方式（`間隔 − 処理時間` だけ待機）。サーバー側も単一ワーカーで直列化。UIが固まりません。
- **ストリーミング**: `/narrate` は SSE で増分テキストを流し、ブラウザは逐次表示。`停止`は
  `AbortController` でリクエストごと中断します。
- **短文重視**: `max_tokens` を小さく（既定96）、プロンプトで「短く・見えるものだけ」を指示。
- **言語連動**: 文体プリセットの `lang` に応じて `utterance.lang`（`ja-JP` / `en-US`）を切替。
  前の読み上げは `speechSynthesis.cancel()` で止めてから再生し、重複を防ぎます。

ファイル構成:

```
realtime_vlm/
├─ index.html   … ブラウザUI（カメラ / 表示 / TTS / 実況ループ）
├─ server.py    … MLX バックエンド（Gemma 4 実行 + 静的配信 + /narrate SSE）
├─ run.sh       … ワンコマンド起動（uv run）
├─ README.md
└─ plan.md      … 元の設計書
```

---

## トラブルシューティング

| 症状 | 対処 |
|---|---|
| 「バックエンド未接続」と出る | `./run.sh` が起動しているか、表示された URL を開いているか確認 |
| `There is no Stream(gpu, 1)` | 本実装は対策済み（単一ワーカースレッド）。改造時は MLX 操作を1スレッドに集約 |
| カメラが映らない | アドレスバーのカメラ設定で許可。`localhost` で開いているか確認 |
| 実況が長すぎる/暴走 | 詳細設定で `最大トークン数` を下げる |
| 音声が出ない | OS に対象言語の音声が無い場合あり。`音声: ON` の状態とテキスト表示で確認 |
| モデルを変えたい | `./run.sh --model <repo-id>` |

---

## 補足：当初案（ブラウザ内 WebGPU）との違い

`plan.md` は MediaPipe LLM Inference（WebGPU・ブラウザ内実行・`.litertlm`）を想定していました。
しかし手元の Gemma 4 は **MLX 形式（`.safetensors`）** で WebGPU 版とは非互換だったため、
**既存モデルをそのまま活かせる「ローカル MLX バックエンド + ブラウザUI」構成**に変更しています。
`plan.md` の本質（完全ローカル・短文実況・音声メイン・キュー防止・言語切替）はすべて満たしています。

ブラウザ内 WebGPU 版（MediaPipe）に戻したい場合は、Web互換の `gemma-3n-*-Web.litertlm` を入手すれば
当時の構成でも実装可能です（その場合 cross-origin isolation 用のヘッダ付き配信が必要）。
