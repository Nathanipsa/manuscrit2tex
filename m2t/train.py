import torch
from torch.utils.data import DataLoader

from m2t.data import LineDataset, WidthBucketSampler, collate, MATHWRITING
from m2t.vocab import Vocab
from m2t.model import Im2Latex


DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

NUM_EPOCH = 1
MAX_STEP = 300


def loading_ALL():
    vocab = Vocab.load(MATHWRITING / "vocab.json")
    voc_len = len(vocab)
    train = MATHWRITING / "train.jsonl"
    synth = MATHWRITING / "synthetic.jsonl"
    return vocab, train, synth, voc_len

def train_one_epoch(optimizer, criterion, model,
          loader
          ):
    total_loss = 0
    count = 0

    model.train()

    for step, (images, widths, tgt_in, tgt_out) in enumerate(loader):
        if step == MAX_STEP:
            break
        images = images.to(DEVICE)
        widths = widths.to(DEVICE)
        tgt_in = tgt_in.to(DEVICE)
        tgt_out = tgt_out.to(DEVICE)

        optimizer.zero_grad()

        logits = model(images, widths, tgt_in)
        loss = criterion(logits.flatten(0, 1), tgt_out.flatten(0, -1))

        loss.backward()
        optimizer.step()

        if step % 20 == 0:
            print(f"step : {step}, loss : {loss.item()}")

        total_loss += loss.item()
        count += 1

    mean_loss = total_loss / count

    return mean_loss




def main():
    vocab, train, synth, voc_len = loading_ALL()

    linedataset = LineDataset([train, synth], vocab)
    sampler = WidthBucketSampler(linedataset.widths, max_width_sum=16384)
    loader = DataLoader(linedataset, batch_sampler=sampler, collate_fn=collate, num_workers=4, persistent_workers=True, pin_memory=True)

    model = Im2Latex(voc_len).to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.01)
    criterion = torch.nn.CrossEntropyLoss(ignore_index=Vocab.PAD)

    for epoch in range(NUM_EPOCH):
        sampler.set_epoch(epoch)
        mean_loss = train_one_epoch(optimizer, criterion, model, loader)

        print(f"epoch : {epoch}, mean loss : {mean_loss}")


if __name__ == "__main__":
    main()







"""
def evaluate():
    with torch.no_grad():
        greedy_decoded = model.greedy_decode(images, widths, Vocab.BOS, Vocab.EOS)
        out_greed = zip(greedy_decoded, tgt_out.tolist())
    
        egalites = 0
        for pred, tgt in out_greed:
            if vocab.decode(pred) == vocab.decode(tgt):
                egalites += 1
        exact_match = egalites / len(images)
        print(f"exact_match : {exact_match}")
"""