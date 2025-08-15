import fasttext
m = fasttext.train_unsupervised(
    input="multilingual_corpus_local.txt",
    model="skipgram",
    dim=100, epoch=30, lr=0.05, ws=5,
    minCount=2, minn=2, maxn=5, thread=4
)
m.save_model("ft_multi.bin")
print("Saved: ft_multi.bin")