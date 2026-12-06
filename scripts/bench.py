# -*- coding: utf-8 -*-
"""
ローカルLLMで「AIとの長い会話」を引き継ぎ用に要約し、速さ・長さ・メモリを測るスクリプト。
- 必要なもの: Python 3 / Ollama(起動していること)
- 追加のインストールは不要(標準ライブラリだけで動きます)

使い方:
  1) このファイルと同じフォルダに「convs」フォルダを作り、会話のテキスト(.txt)を入れる
  2) コマンドプロンプトで:  python bench.py
  3) 結果は「results」フォルダに保存されます
"""
import json, os, subprocess, sys, time, urllib.request, datetime

# 試すモデル(ollama pull 済みのものだけ使われます)
MODELS = ["qwen2.5:3b", "qwen2.5:7b", "gemma2:9b"]

OLLAMA = "http://localhost:11434"
HERE = os.path.dirname(os.path.abspath(__file__))
CONV_DIR = os.path.join(HERE, "convs")
OUT_DIR = os.path.join(HERE, "results")

PROMPT = """以下は、ユーザーとAIアシスタントの会話の記録です。
この会話を、別のAIに引き継ぐための「引き継ぎメモ」にまとめてください。

条件:
- 日本語で、800文字以内
- 次の見出しで書く: 【目的】【決まったこと】【今の状況】【未解決の問題・次にやること】
- 数字、ファイル名、固有名詞、ユーザーの条件や好みは省略せずに残す
- 挨拶や相槌は書かない

--- 会話ここから ---
{conv}
--- 会話ここまで ---"""


def rule_based(conv, limit=6000):
    """AI Context Bridgeの今の方式に近い圧縮(先頭と末尾を残して真ん中を省略)"""
    if len(conv) <= limit:
        return conv
    head = conv[: limit // 3]
    tail = conv[-(limit * 2 // 3):]
    return head + "\n...中略...\n" + tail


def installed_models():
    with urllib.request.urlopen(OLLAMA + "/api/tags", timeout=10) as r:
        return {m["name"] for m in json.load(r)["models"]}


def gpu_mem_mb():
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True, timeout=10)
        return int(out.strip().splitlines()[0])
    except Exception:
        return None


def generate(model, prompt):
    body = json.dumps({
        "model": model, "prompt": prompt, "stream": False,
        "options": {"num_ctx": 16384, "temperature": 0.2},
    }).encode("utf-8")
    req = urllib.request.Request(OLLAMA + "/api/generate", data=body,
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=1800) as r:
        res = json.load(r)
    res["_wall_sec"] = time.time() - t0
    return res


def main():
    if not os.path.isdir(CONV_DIR):
        os.makedirs(CONV_DIR)
        print("convs フォルダを作りました。会話の .txt を入れてから、もう一度実行してください。")
        return
    convs = sorted(f for f in os.listdir(CONV_DIR) if f.endswith(".txt"))
    if not convs:
        print("convs フォルダに .txt がありません。")
        return
    try:
        have = installed_models()
    except Exception as e:
        print("Ollama に接続できません。Ollama を起動してください:", e)
        return
    models = [m for m in MODELS if m in have]
    if not models:
        print("試せるモデルがありません。例: ollama pull qwen2.5:7b")
        return

    os.makedirs(OUT_DIR, exist_ok=True)
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M")
    rows = []
    for cf in convs:
        conv = open(os.path.join(CONV_DIR, cf), encoding="utf-8", errors="replace").read()
        base = rule_based(conv)
        name = os.path.splitext(cf)[0]
        open(os.path.join(OUT_DIR, f"{name}__rule.txt"), "w", encoding="utf-8").write(base)
        rows.append({"会話": cf, "方式": "ルール(先頭+末尾)", "元の文字数": len(conv),
                     "出力文字数": len(base)})
        print(f"\n=== {cf}({len(conv)}文字) ===")
        for m in models:
            print(f"  {m} で要約中...", flush=True)
            before = gpu_mem_mb()
            try:
                r = generate(m, PROMPT.format(conv=conv))
            except Exception as e:
                print("   失敗:", e)
                rows.append({"会話": cf, "方式": m, "エラー": str(e)})
                continue
            after = gpu_mem_mb()
            text = r.get("response", "")
            ev_n, ev_d = r.get("eval_count", 0), r.get("eval_duration", 1) / 1e9
            pr_n, pr_d = r.get("prompt_eval_count", 0), r.get("prompt_eval_duration", 1) / 1e9
            row = {
                "会話": cf, "方式": m, "元の文字数": len(conv), "出力文字数": len(text),
                "入力トークン": pr_n, "入力処理(トークン/秒)": round(pr_n / pr_d, 1) if pr_d else None,
                "生成トークン": ev_n, "生成速度(トークン/秒)": round(ev_n / ev_d, 1) if ev_d else None,
                "合計時間(秒)": round(r["_wall_sec"], 1),
                "GPUメモリ(前MB)": before, "GPUメモリ(後MB)": after,
                "入力が途中で切れた可能性": pr_n >= 16384 - 50,
            }
            rows.append(row)
            open(os.path.join(OUT_DIR, f"{name}__{m.replace(':', '_')}.txt"), "w",
                 encoding="utf-8").write(text)
            print(f"   {row['合計時間(秒)']}秒 / 生成 {row['生成速度(トークン/秒)']} tok/s / "
                  f"出力 {len(text)}文字")

    path = os.path.join(OUT_DIR, f"summary_{stamp}.json")
    json.dump(rows, open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print("\n完了。結果:", path)
    print("results フォルダの中身をまとめて Claude に送ってください。")


if __name__ == "__main__":
    main()
