# local-llm-handoff-bench

AIとの長い会話を、別のAIに引き継ぐための「引き継ぎメモ」を、手元のPCのローカルLLM(Ollama)で作る実験のコードと結果です。

Zennfes Autumn 2026「私の考えるハイブリッドLLM」実践部門の記事で使いました。
記事: https://zenn.dev/yugalab/articles/9f808feca87c75

## 結論

![長い会話3本の引き継ぎテストの正解数](fig/fig1_scores.png)

- 会話全体をローカルLLMに要約させる方式(B・C)は、長い会話で15問中0〜2問しか引き継げなかった
- 最初と最後をそのまま残すだけのルール方式(LLMなし)は15問中9問
- **最初と最後はそのまま残し、真ん中だけをローカルLLMで要約する方式(D)** が一番よく、5モデルで15問中12〜14問

## 環境

- Windows / RTX 3060 Ti(VRAM 8GB)/ メモリ 32GB
- Ollama 0.40.21
- モデル: qwen2.5:3b, qwen2.5:7b, gemma2:9b, gemma4:e4b, qwen3.5:4b
- Python 3.12(標準ライブラリのみ)

## 使い方

1. Ollama を入れて、使うモデルを `ollama pull` する
2. `scripts` フォルダの中に `convs` フォルダを作り、会話のテキスト(.txt)を入れる
3. 実行する

```
python scripts/bench_all.py
```

結果は `scripts/results4` フォルダに保存されます。途中で止めても、もう一度実行すれば続きから動きます。

| スクリプト | 内容 |
|---|---|
| `bench.py` | 1回目。モデルごとの要約、速度、GPUメモリ |
| `bench2.py` | 方式A(指示が先)・B(指示が後ろ)・C(分割要約)の比較 |
| `bench3.py` | 方式D(最初と最後を残し、真ん中だけ要約)の最初の版 |
| `bench_all.py` | 長い会話3本 × 全モデル × 方式B・C・D、入力の切り捨ての確認 |

## 結果ファイル

- `results/summary*.json`: 時間、入力トークン数、出力の長さなどの記録
- `results/questions.md`: 引き継ぎテストの問題と正解
- `results/handoff_results_round1.md`, `results/handoff_results_all.md`: 引き継ぎテストの採点結果

実験に使った会話の本文と、モデルが作った引き継ぎメモの本文は、個人の会話なので入れていません。

## 評価のしかた

引き継ぎメモを Gemini の新しいチャットに貼り、「メモだけを根拠に答えて。分からないことは分からないと答えて」と頼んで、会話の最初・真ん中・最後から作った5問に答えてもらいました。

## 注意

- Ollama の古いモデル(qwen2.5・gemma2)は、長い入力の先頭を黙って切ります(`num_ctx` の半分+2トークンで止まる)。新しいモデル(gemma4・qwen3.5)は、エラーで拒否します。
- 実験コードと記事の下書きは、Claude(Anthropic)の補助を借りて作りました。
