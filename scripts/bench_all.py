# -*- coding: utf-8 -*-
"""
bench_all.py: 長い会話(conv3, conv4, conv5)で、全方式 × 全モデルの引き継ぎメモを作る。
あわせて「入力が文脈長の半分で切られるか」を確かめる。

方式:
  B 指示を後ろ  / C 分割要約 / D ルール+真ん中だけ要約(ルール方式はモデル不要なので1回だけ)
使い方:  python bench_all.py
結果は results4 フォルダに保存されます。
"""
import json, os, time, urllib.request, urllib.error, datetime

MODELS = ["qwen2.5:3b", "qwen2.5:7b", "gemma2:9b", "gemma4:e4b", "qwen3.5:4b"]
TARGETS = ["conv3_long.txt", "conv4_long_gemini.txt", "conv5_long_gemini.txt"]
OLLAMA = "http://localhost:11434"
HERE = os.path.dirname(os.path.abspath(__file__))
CONV_DIR = os.path.join(HERE, "convs")
OUT_DIR = os.path.join(HERE, "results4")
NUM_CTX, CHUNK, HEAD, TAIL = 16384, 4000, 2000, 4000
MAX_OUT = 1500  # 1回の出力の上限トークン(小さいモデルが止まらずに書き続けるのを防ぐ)
MID_CAP = 400  # 真ん中の要約1つあたりの上限文字数(3bが指示を無視して長くなったため)

RULES = """条件:
- 日本語で、800文字以内
- 次の見出しで書く: 【目的】【決まったこと】【今の状況】【未解決の問題・次にやること】
- 数字、ファイル名、固有名詞、ユーザーの条件や好みは省略せずに残す
- 挨拶や相槌は書かない"""
P_B = "--- 会話ここから ---\n{conv}\n--- 会話ここまで ---\n\n上は、ユーザーとAIアシスタントの会話の記録です。\nこの会話を、別のAIに引き継ぐための「引き継ぎメモ」にまとめてください。\n\n" + RULES
P_CHUNK = "--- 会話の一部({i}/{n})ここから ---\n{conv}\n--- ここまで ---\n\n上は、長い会話の一部です。この部分で出てきた、決まったこと・数字・固有名詞・条件・未解決のことを、箇条書きで400文字以内に書き出してください。日本語で、挨拶は不要です。"
P_MERGE = "--- メモここから ---\n{conv}\n--- メモここまで ---\n\n上は、1つの長い会話を前から順に区切って作ったメモです。これをまとめて、別のAIに引き継ぐための「引き継ぎメモ」を作ってください。後ろのメモほど新しい内容です。\n\n" + RULES
P_MID = "--- 会話の一部({i}/{n})ここから ---\n{conv}\n--- ここまで ---\n\n上は、長い会話の真ん中の一部です。この部分で出てきた、決まったこと・数字・固有名詞(企画名やタイトル)・条件を、箇条書きで300文字以内に書き出してください。日本語で、挨拶は不要です。"


def gen(model, prompt, num_ctx=NUM_CTX):
    body = {"model": model, "prompt": prompt, "stream": False,
            "options": {"num_ctx": num_ctx, "temperature": 0.2, "num_predict": MAX_OUT}}
    if model.startswith(("qwen3", "gemma4")) and model not in NO_THINK_FLAG:
        body["think"] = False  # 考える過程(thinking)を出さない
    req = urllib.request.Request(OLLAMA + "/api/generate", data=json.dumps(body).encode("utf-8"),
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=3600) as r:
            return json.load(r)
    except urllib.error.HTTPError as e:
        msg = e.read().decode("utf-8", "replace")
        if e.code == 400 and "think" in body and "think" in msg.lower():
            print(f"   ({model} は think の指定を受け付けないので外します: {msg[:120]})", flush=True)
            NO_THINK_FLAG.add(model)
            return gen(model, prompt, num_ctx)
        raise RuntimeError(f"Ollamaのエラー {e.code}: {msg[:300]}")


NO_THINK_FLAG = set()


def running(model):
    try:
        with urllib.request.urlopen(OLLAMA + "/api/ps", timeout=10) as r:
            for m in json.load(r).get("models", []):
                if m.get("name") == model or m.get("model") == model:
                    v, s = m.get("size_vram"), m.get("size")
                    return m.get("context_length"), (round(v / s * 100) if v and s else None)
    except Exception:
        pass
    return None, None


def split(text, n):
    parts, buf = [], ""
    for line in text.splitlines(keepends=True):
        while len(line) > n:  # 1行が長すぎる場合も分ける
            if buf:
                parts.append(buf); buf = ""
            parts.append(line[:n]); line = line[n:]
        if len(buf) + len(line) > n and buf:
            parts.append(buf); buf = ""
        buf += line
    if buf:
        parts.append(buf)
    return parts


def save(name, text):
    open(os.path.join(OUT_DIR, name), "w", encoding="utf-8").write(text)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    with urllib.request.urlopen(OLLAMA + "/api/tags", timeout=10) as r:
        have = {m["name"] for m in json.load(r)["models"]}
    models = [m for m in MODELS if m in have]
    print("使うモデル:", models)
    convs = {f: open(os.path.join(CONV_DIR, f), encoding="utf-8", errors="replace").read()
             for f in TARGETS if os.path.exists(os.path.join(CONV_DIR, f))}
    sp = os.path.join(OUT_DIR, "summary4.json")
    old = json.load(open(sp, encoding="utf-8")) if os.path.exists(sp) else []
    rows = old.get("rows", []) if isinstance(old, dict) else old  # 前の版はリストで保存していた
    done = {(r["モデル"], r["会話"], r["方式"]) for r in rows}

    def keep():
        json.dump({"rows": rows, "truncation": []}, open(sp, "w", encoding="utf-8"), ensure_ascii=False, indent=2)

    # ルール方式(モデル不要)
    for f, conv in convs.items():
        save(f"{f[:-4]}__rule.txt", conv[:HEAD] + "\n...中略...\n" + conv[-TAIL:])

    for m in models:
        print(f"\n### {m}(ウォームアップ中...)", flush=True)
        try:
            gen(m, "こんにちは")
        except Exception as e:
            print(f"   {m} は動かせなかったので、とばします: {e}", flush=True)
            continue
        ctx, vram = running(m)
        print(f"   文脈長: {ctx} / GPUに載った割合: {vram}%", flush=True)
        for f, conv in convs.items():
            name = f[:-4]
            base = f"{name}__{m.replace(':', '_')}"
            for meth in ["B", "C", "D"]:
                if (m, f, meth) in done:
                    print(f"   {f} {meth}: 済み(とばす)", flush=True)
                    continue
                t0 = time.time()
                row = {"モデル": m, "会話": f, "方式": meth, "元の文字数": len(conv)}
                if meth == "B":
                    try:
                        r = gen(m, P_B.format(conv=conv)); text = r.get("response", "")
                    except RuntimeError as e:
                        if "longer than the context" not in str(e):
                            raise
                        # 新しいモデルは、長すぎる入力を黙って切らずに「拒否」する
                        r = {}; text = ""; row["エラー"] = "入力が文脈長より長いため拒否された"
                    row.update({"入力トークン": r.get("prompt_eval_count"), "出力トークン": r.get("eval_count"),
                                "文脈長": ctx, "GPU割合%": vram})
                elif meth == "C":
                    parts = split(conv, CHUNK); notes = []; hit = 0
                    for i, p in enumerate(parts, 1):
                        rr = gen(m, P_CHUNK.format(i=i, n=len(parts), conv=p))
                        hit += rr.get("eval_count", 0) >= MAX_OUT
                        notes.append(f"[{i}/{len(parts)}]\n" + rr.get("response", ""))
                    r = gen(m, P_MERGE.format(conv="\n\n".join(notes))); text = r.get("response", "")
                    row.update({"呼び出し回数": len(parts) + 1, "まとめの入力トークン": r.get("prompt_eval_count"),
                                "上限まで書き続けた回数": hit})
                else:
                    mid = conv[HEAD:-TAIL]; parts = split(mid, CHUNK); notes = []; hit = 0
                    for i, p in enumerate(parts, 1):
                        rr = gen(m, P_MID.format(i=i, n=len(parts), conv=p))
                        hit += rr.get("eval_count", 0) >= MAX_OUT
                        notes.append(rr.get("response", "").strip()[:MID_CAP])  # 長すぎる要約は切る
                    text = (conv[:HEAD] + "\n\n...(ここから真ん中の要約)...\n" + "\n\n".join(notes)
                            + "\n...(真ん中の要約ここまで)...\n\n" + conv[-TAIL:])
                    row.update({"呼び出し回数": len(parts), "上限まで書き続けた回数": hit})
                row["時間(秒)"] = round(time.time() - t0, 1)
                row["出力文字数"] = len(text)
                save(f"{base}__{meth}.txt", text)
                rows.append(row); keep()
                print(f"   {f} {meth}: {row['時間(秒)']}秒 / 出力 {len(text)}文字", flush=True)

    # 切り捨ての確認: 文脈長を変えて、入力トークンがどこで止まるか
    print("\n### 切り捨ての確認(qwen2.5:7b / conv5)", flush=True)
    trunc = []
    if "qwen2.5:7b" in models and "conv5_long_gemini.txt" in convs:
        for nc in [4096, 8192, 16384, 32768]:
            try:
                r = gen("qwen2.5:7b", P_B.format(conv=convs["conv5_long_gemini.txt"]), num_ctx=nc)
                ctx, vram = running("qwen2.5:7b")
                trunc.append({"指定した文脈長": nc, "確保された文脈長": ctx, "入力トークン": r.get("prompt_eval_count"),
                              "GPU割合%": vram, "生成速度": round(r.get("eval_count", 0) / (r.get("eval_duration", 1) / 1e9), 1)})
                print("   ", trunc[-1], flush=True)
            except Exception as e:
                trunc.append({"指定した文脈長": nc, "エラー": str(e)}); print("   ", nc, "エラー", e)
    json.dump({"rows": rows, "truncation": trunc}, open(os.path.join(OUT_DIR, "summary4.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    print("\n完了。")


if __name__ == "__main__":
    main()
