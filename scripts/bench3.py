# -*- coding: utf-8 -*-
"""
bench3.py: 「ルール方式 + 真ん中だけローカルLLMで要約」の組み合わせ(方式D)を作る。

方式D の作り方:
  - 会話の先頭 2,000文字 は そのまま残す(最初の依頼・前提)
  - 会話の末尾 4,000文字 は そのまま残す(最新の結論)
  - その間(真ん中)だけを 約4,000文字ずつ ローカルLLMで箇条書きメモにする
  - 「先頭 → 真ん中のメモ → 末尾」の順につなげる

使い方:  python bench3.py
結果は results3 フォルダに保存されます。
"""
import json, os, time, urllib.request

MODELS = ["qwen2.5:3b", "qwen2.5:7b", "gemma2:9b"]
OLLAMA = "http://localhost:11434"
HERE = os.path.dirname(os.path.abspath(__file__))
CONV_DIR = os.path.join(HERE, "convs")
OUT_DIR = os.path.join(HERE, "results3")
HEAD, TAIL, CHUNK = 2000, 4000, 4000

PROMPT = ("--- 会話の一部({i}/{n})ここから ---\n{conv}\n--- ここまで ---\n\n"
          "上は、長い会話の真ん中の一部です。この部分で出てきた、決まったこと・数字・"
          "固有名詞(企画名やタイトル)・条件を、箇条書きで300文字以内に書き出してください。"
          "日本語で、挨拶は不要です。")


def gen(model, prompt):
    body = json.dumps({"model": model, "prompt": prompt, "stream": False,
                       "options": {"num_ctx": 8192, "temperature": 0.2}}).encode("utf-8")
    req = urllib.request.Request(OLLAMA + "/api/generate", data=body,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=1800) as r:
        return json.load(r)


def split(text, n):
    parts, buf = [], ""
    for line in text.splitlines(keepends=True):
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
    rows = []
    for cf in sorted(f for f in os.listdir(CONV_DIR) if f.endswith(".txt")):
        conv = open(os.path.join(CONV_DIR, cf), encoding="utf-8", errors="replace").read()
        if len(conv) <= HEAD + TAIL:
            print(f"{cf}: 短いので省略(ルール方式と同じになる)")
            continue
        head, mid, tail = conv[:HEAD], conv[HEAD:-TAIL], conv[-TAIL:]
        parts = split(mid, CHUNK)
        name = os.path.splitext(cf)[0]
        for m in models:
            print(f"{cf} / {m}: 真ん中 {len(mid)}文字 を {len(parts)} 分割で要約中...", flush=True)
            gen(m, "こんにちは")  # ウォームアップ
            t0 = time.time()
            notes = []
            for i, p in enumerate(parts, 1):
                r = gen(m, PROMPT.format(i=i, n=len(parts), conv=p))
                notes.append(r.get("response", "").strip())
            sec = time.time() - t0
            text = (head + "\n\n...(ここから真ん中の要約)...\n" + "\n\n".join(notes)
                    + "\n...(真ん中の要約ここまで)...\n\n" + tail)
            open(os.path.join(OUT_DIR, f"{name}__{m.replace(':', '_')}__D.txt"), "w",
                 encoding="utf-8").write(text)
            rows.append({"会話": cf, "モデル": m, "方式": "D ルール+真ん中だけ要約",
                         "元の文字数": len(conv), "真ん中の文字数": len(mid), "分割数": len(parts),
                         "要約にかかった時間(秒)": round(sec, 1), "出力文字数": len(text)})
            print(f"   {round(sec, 1)}秒 / 出力 {len(text)}文字", flush=True)
    json.dump(rows, open(os.path.join(OUT_DIR, "summary3.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    print("\n完了。")


if __name__ == "__main__":
    main()
