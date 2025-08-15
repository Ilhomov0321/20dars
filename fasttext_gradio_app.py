import os
import argparse
import re
import html
from functools import lru_cache
import numpy as np
import gradio as gr

try:
    import fasttext
except Exception as e:
    raise RuntimeError("FastText not installed. Try: pip install fasttext-wheel") from e

parser = argparse.ArgumentParser()
parser.add_argument("--model", default="ft_multi.bin", help="Path to FastText .bin model")
parser.add_argument("--topk", type=int, default=5, help="Top-K nearest neighbors per token")
parser.add_argument("--max_tokens", type=int, default=20, help="Process only last N tokens for speed")
args, _ = parser.parse_known_args()

if not os.path.exists(args.model):
    raise FileNotFoundError(f"Model not found: {args.model}")

MODEL = fasttext.load_model(args.model)
VOCAB = set(MODEL.get_words())
DIM = MODEL.get_dimension()

TOKEN_RE = re.compile(r"[^\W_]+(?:['’][^\W_]+)?", re.UNICODE)  # words w/ optional apostrophe (o'zbek, etc.)

def tokenize(text: str):
    return TOKEN_RE.findall(text.lower())

@lru_cache(maxsize=100000)
def in_vocab(token: str) -> bool:
    return token in VOCAB

def neighbors(token: str, k: int):
    try:
        return MODEL.get_nearest_neighbors(token, k=k)
    except Exception:
        return []

def token_info(token: str, k: int):
    inv = in_vocab(token)
    nns = neighbors(token, k)
    nn_list = [{"score": round(float(score), 3), "word": nn} for score, nn in nns]
    return {
        "token": token,
        "in_vocab": inv,
        "nn": nn_list,
    }

def render_html_table(rows):
    th = "<tr><th>#</th><th>token</th><th>in_vocab</th><th>nearest neighbors (score, word)</th></tr>"
    trs = []
    for i, r in enumerate(rows, 1):
        nn_str = ", ".join([f"{n['score']}: {html.escape(n['word'])}" for n in r["nn"]])
        token_html = html.escape(r["token"])
        inv_html = "✅" if r["in_vocab"] else "❌"
        trs.append(f"<tr><td>{i}</td><td><code>{token_html}</code></td><td>{inv_html}</td><td>{nn_str}</td></tr>")
    style = """
    <style>
    table { width: 100%; border-collapse: collapse; }
    th, td { border: 1px solid #ddd; padding: 8px; font-family: ui-monospace, Menlo, Consolas, monospace; }
    th { background: #f7f7f7; text-align: left; }
    code { background: #f0f0f0; padding: 2px 4px; border-radius: 4px; }
    </style>
    """
    return style + "<table>" + th + "".join(trs) + "</table>"

def analyze_text(text):
    toks = tokenize(text)
    if not toks:
        return "Matn kiriting..."
    toks = toks[-args.max_tokens:]  # keep last N
    rows = [token_info(t, args.topk) for t in toks]
    return render_html_table(rows)

def sentence_vector(text):
    toks = tokenize(text)
    if not toks:
        return f"dim={DIM}\n" + " ".join(["0"] * 10) + " ..."
    vecs = [MODEL.get_word_vector(t) for t in toks]
    v = np.mean(vecs, axis=0)
    preview = " ".join([f"{x:.3f}" for x in v[:10]])
    return f"dim={DIM}\n{preview} ..."

with gr.Blocks(title="FastText Real-time Word Detector") as demo:
    gr.Markdown("# FastText Real-time Word Detector")
    gr.Markdown(
        "As you type, each token is **detected**: we show whether it's in the FastText vocabulary "
        "and list its top-k nearest neighbors (via subword embeddings)."
    )

    with gr.Row():
        txt = gr.Textbox(
            label="Type text here (supports uz/en/ru/kk/de)",
            lines=6,
            placeholder="Matn yozing...",
            show_label=True
        )
    with gr.Row():
        out_table = gr.HTML(label="Per-token analysis (live)")
    with gr.Row():
        sent_vec = gr.Textbox(label="Sentence vector (first 10 dims preview)", lines=2)

    txt.change(fn=analyze_text, inputs=txt, outputs=out_table)
    txt.change(fn=sentence_vector, inputs=txt, outputs=sent_vec)

    gr.Markdown(
        "Tips:\n"
        "- `in_vocab` = ✅ means the token exists in FastText vocabulary; ❌ means OOV (subword will still work).\n"
        "- Only last N tokens are processed (default 20) to keep it fast.\n"
    )

if __name__ == "__main__":
    demo.launch(share=True)
