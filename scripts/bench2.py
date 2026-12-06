# -*- coding: utf-8 -*-
"""
bench2.py: 長い会話で「入力が切り捨てられる」問題への対策を比べる実験。

比べる方式(すべて同じモデルで実行):
  A. そのまま   : 1回目と同じ(指示 → 会話)。長いと先頭の指示ごと切られる
  B. 指示を後ろ : 会話 → 指示 の順にする。切られても指示は残る
  C. 分割要約   : 会話を約4,000文字ずつに分けて要約し、最後にまとめ直す

使い方:  python bench2.py
結果は results2 フォルダに保存されます。
"""
import json, os, subprocess, time, urllib.request, datetime

MODELS = ["qwen2.5:3b", "qwen2.5:7b", "gemma2:9b"]
OLLAMA = "http://localhost:11434"
HERE = os.path.dirname(os.path.abspath(__file__))
CONV_DIR = os.path.join(HERE, "convs")
OUT_DIR = os.path.join(HERE, "results2")
NUM_CTX = 16384
CHUNK = 4000

RULES = """条件:
- 日本語で、800文字以内
- 次の見出しで書く: 【目的】【決まったこと】【今の状況】【未解決の問題・次にやること】
- 数字、ファイル名、固有名詞、ユーザーの条件や好みは省略せずに残す
- 挨拶や相槌は書かない"""

PROMPT_A = "以下は、ユーザーとAIアシスタントの会話の記録です。\nこの会話を、別のAIに引き継ぐための「引き継ぎメモ」にまとめてください。\n\n" + RULES + "\n\n--- 会話ここから ---\n{conv}\n--- 会話ここまで ---"
PROMPT_B = "--- 会話ここから ---\n{conv}\n--- 会話ここまで ---\n\n上は、ユーザーとAIアシスタントの会話の記録です。\nこの会話を、別のAIに引き継ぐための「引き継ぎメモ」にまとめてください。\n\n" + RULES
PROMPT_CHUNK = "--- 会話の一部({i}/{n})ここから ---\n{conv}\n--- ここまで ---\n\n上は、長い会話の一部です。この部分で出てきた、決まったこと・数字・固有名詞・条件・未解決のことを、箇条書きで400文字以内に書き出してください。日本語で、挨拶は不要です。"
PROMPT_MERGE = "--- メモここから ---\n{conv}\n--- メモここまで ---\n\n上は、1つの長い会話を前から順に区切って作ったメモです。これをまとめて、別のAIに引き継ぐための「引き継ぎメモ」を作ってください。後ろのメモほど新しい内容です。\n\n" + RULES


def gpu_mem_mb():
    try:
        out = subprocess.check_output(["nvidia-smi", "--query-gpu=memory.used",
                                       "--format=csv,noheader,nounits"], text=True, timeout=10)
        return int(out.strip().splitlines()[0])
    except Exception:
        return None


def gen(model, prompt):
    body = json.dumps({"model": model, "prompt": prompt, "stream": False,
                       "options": {"num_ctx": NUM_CTX, "temperature": 0.2}}).encode("utf-8")
    req = urllib.request.Request(OLLAMA + "/api/generate", data=body,
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=1800) as r:
        res = json.load(r)
    res["_sec"] = time.time() - t0
    return res


def running_ctx(model):
    """Ollama が実際に確保した文脈の長さ(取れない版もある)"""
    try:
        with urllib.request.urlopen(OLLAMA + "/api/ps", timeout=10) as r:
            for m in json.load(r).get("models", []):
                if m.get("name") == model or m.get("model") == model:
                    return m.get("context_length"), m.get("size_vram"), m.get("size")
    except Exception:
        pass
    return None, None, None


def split(conv, n):
    parts, buf = [], ""
    for line in conv.splitlines(keepends=True):
        if len(buf) + len(line) > n and buf:
            parts.append(buf); buf = ""
        buf += line
    if buf:
        parts.append(buf)
    return parts


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    with urllib.request.urlopen(OLLAMA + "/api/tags", timeout=10) as r:
        have = {m["name"] for m in json.load(r)["models"]}
    models = [m for m in MODELS if m in have]
    convs = sorted(f for f in os.listdir(CONV_DIR) if f.endswith(".txt"))
    rows = []

    for m in models:
        print(f"\n### {m}(ウォームアップ中...)", flush=True)
        gen(m, "こんにちは")  # 読み込み時間を計測から外す
        ctx, vram, size = running_ctx(m)
        print(f"   確保された文脈長: {ctx} / VRAMに載った割合: "
              f"{round(vram / size * 100) if vram and size else '不明'}%")
        for cf in convs:
            conv = open(os.path.join(CONV_DIR, cf), encoding="utf-8", errors="replace").read()
            name = os.path.splitext(cf)[0]
            for mode in ["A", "B", "C"]:
                if mode == "C" and len(conv) <= CHUNK * 1.5:
                    continue
                before = gpu_mem_mb()
                t0 = time.time()
                if mode == "A":
                    r = gen(m, PROMPT_A.format(conv=conv)); calls = [r]
                elif mode == "B":
                    r = gen(m, PROMPT_B.format(conv=conv)); calls = [r]
                else:
                    parts = split(conv, CHUNK)
                    notes = []
                    calls = []
                    for i, p in enumerate(parts, 1):
                        rr = gen(m, PROMPT_CHUNK.format(i=i, n=len(parts), conv=p))
                        calls.append(rr); notes.append(f"[{i}/{len(parts)}]\n" + rr.get("response", ""))
                    r = gen(m, PROMPT_MERGE.format(conv="\n\n".join(notes))); calls.append(r)
                sec = time.time() - t0
                text = r.get("response", "")
                max_in = max(c.get("prompt_eval_count", 0) for c in calls)
                ev_n = sum(c.get("eval_count", 0) for c in calls)
                ev_d = sum(c.get("eval_duration", 0) for c in calls) / 1e9
                row = {"モデル": m, "会話": cf, "方式": {"A": "A そのまま", "B": "B 指示を後ろ", "C": "C 分割要約"}[mode],
                       "元の文字数": len(conv), "呼び出し回数": len(calls), "最大入力トークン": max_in,
                       "確保された文脈長": ctx, "生成速度(トークン/秒)": round(ev_n / ev_d, 1) if ev_d else None,
                       "合計時間(秒)": round(sec, 1), "出力文字数": len(text),
                       "見出しを守った": all(h in text for h in ["【目的】", "【決まったこと】", "【今の状況】"]),
                       "GPUメモリ(前MB)": before, "GPUメモリ(後MB)": gpu_mem_mb()}
                rows.append(row)
                open(os.path.join(OUT_DIR, f"{name}__{m.replace(':', '_')}__{mode}.txt"), "w",
                     encoding="utf-8").write(text)
                print(f"   {cf} {row['方式']}: {row['合計時間(秒)']}秒 / 入力最大 {max_in} tok / "
                      f"見出し {'OK' if row['見出しを守った'] else 'NG'}", flush=True)

    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M")
    path = os.path.join(OUT_DIR, f"summary2_{stamp}.json")
    json.dump(rows, open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print("\n完了。結果:", path)


if __name__ == "__main__":
    main()
