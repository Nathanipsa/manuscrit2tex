import torch
from torch.utils.data import DataLoader

from m2t.data import LineDataset, WidthBucketSampler, collate, MATHWRITING
from m2t.vocab import Vocab
from m2t.model import Im2Latex


DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

vocab = Vocab.load(MATHWRITING / "vocab.json")
voc_len = len(vocab)
valid = [MATHWRITING / "valid.jsonl"]

linedataset = LineDataset(valid, vocab)
widthbucket = WidthBucketSampler(linedataset.widths, max_width_sum=4096)
loader = DataLoader(linedataset, batch_sampler=widthbucket, collate_fn=collate)

images, widths, tgt_in, tgt_out = next(iter(loader))
images = images.to(DEVICE)
widths = widths.to(DEVICE)
tgt_in = tgt_in.to(DEVICE)
tgt_out = tgt_out.to(DEVICE)

model = Im2Latex(voc_len).to(DEVICE)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
criterion = torch.nn.CrossEntropyLoss(ignore_index=Vocab.PAD)

model.train()

for step in range(300):
    optimizer.zero_grad()

    logits = model(images, widths, tgt_in)
    loss = criterion(logits.flatten(0, 1), tgt_out.flatten(0, -1))

    loss.backward()
    optimizer.step()

    if step % 20 == 0:
        print(f"step : {step}, loss : {loss.item()}")

model.eval()

with torch.no_grad():
    greedy_decoded = model.greedy_decode(images, widths, Vocab.BOS, Vocab.EOS)
    out_greed = zip(greedy_decoded, tgt_out.tolist())

    egalites = 0
    for pred, tgt in out_greed:
        if vocab.decode(pred) == vocab.decode(tgt):
            egalites += 1
    exact_match = egalites / len(images)
    print(f"exact_match : {exact_match}")
