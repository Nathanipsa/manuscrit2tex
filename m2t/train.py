import torch
from torch.utils.data import DataLoader

from m2t.data import LineDataset, WidthBucketSampler, collate, MATHWRITING
from m2t.vocab import Vocab
from m2t.model import Im2Latex


DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

NUM_EPOCH = 1
MAX_STEP = 300
MAX_STEP_VAL = 30
DISPLAYED_COMP = 4


def loading_ALL():
    vocab = Vocab.load(MATHWRITING / "vocab.json")
    voc_len = len(vocab)
    train = MATHWRITING / "train.jsonl"
    synth = MATHWRITING / "synthetic.jsonl"
    valid = MATHWRITING / "valid.jsonl"
    return vocab, train, synth, voc_len, valid


def train_one_epoch(optimizer, criterion, model, loader):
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


@torch.no_grad()
def evaluate(loader, model, vocab, criterion):
    egalites = 0
    cumulated_loss = 0
    evaluated_batch = 0
    distances = 0
    reference_lengths = 0
    nb_ligns = 0
    preds = []
    gts = []

    model.eval()

    for step, (images, widths, tgt_in, tgt_out) in enumerate(loader):
        if step == MAX_STEP_VAL:
            break

        images = images.to(DEVICE)
        widths = widths.to(DEVICE)
        tgt_in = tgt_in.to(DEVICE)
        tgt_out = tgt_out.to(DEVICE)

        evaluated_batch += 1
        nb_ligns += len(images)

        logits = model(images, widths, tgt_in)
        loss = criterion(logits.flatten(0, 1), tgt_out.flatten(0, -1))

        cumulated_loss += loss.item()

        greedy_decoded = model.greedy_decode(images, widths, Vocab.BOS, Vocab.EOS)
        out_greed = zip(greedy_decoded, tgt_out.tolist())

        for pred, tgt in out_greed:
            vocab_pred = vocab.decode(pred)
            preds.append(vocab_pred)
            ground_truth_voc = vocab.decode(tgt)
            gts.append(ground_truth_voc)
            if vocab_pred == ground_truth_voc:
                egalites += 1

            distances += edit_distance(vocab_pred, ground_truth_voc)
            reference_lengths += len(ground_truth_voc)

    TER = distances / reference_lengths

    exact_match = egalites / nb_ligns

    mean_loss = cumulated_loss / evaluated_batch

    return exact_match, mean_loss, TER, preds, gts


def edit_distance(a, b):
    D = [[0 for _ in range(len(b) + 1)] for _ in range(len(a) + 1)]
    for lign in range(len(a) + 1):
        D[lign][0] = lign
    for col in range(len(b) + 1):
        D[0][col] = col

    for lign in range(1, len(a) + 1):
        for col in range(1, len(b) + 1):
            if a[lign - 1] == b[col - 1]:
                D_diag = D[lign - 1][col - 1]
            else:
                D_diag = D[lign - 1][col - 1] + 1

            D_haute = D[lign - 1][col] + 1
            D_gauche = D[lign][col - 1] + 1

            D[lign][col] = min(D_diag, D_gauche, D_haute)

    return D[len(a)][len(b)]


def main():
    vocab, train, synth, voc_len, valid = loading_ALL()

    train_dataset = LineDataset([train, synth], vocab)
    sampler = WidthBucketSampler(train_dataset.widths, max_width_sum=16384)
    loader = DataLoader(train_dataset, batch_sampler=sampler, collate_fn=collate, num_workers=4, persistent_workers=True, pin_memory=True)

    val_dataset = LineDataset([valid], vocab)
    val_sampler = WidthBucketSampler(val_dataset.widths, max_width_sum=16384, shuffle=True, seed=42)
    val_loader = DataLoader(val_dataset, batch_sampler=val_sampler, collate_fn=collate, num_workers=2, persistent_workers=True, pin_memory=True)

    model = Im2Latex(voc_len).to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.01)
    criterion = torch.nn.CrossEntropyLoss(ignore_index=Vocab.PAD)

    for epoch in range(NUM_EPOCH):
        sampler.set_epoch(epoch)
        mean_loss = train_one_epoch(optimizer, criterion, model, loader)
        exact_match, mean_val_loss, TER, preds, gts = evaluate(val_loader, model, vocab, criterion)

        print(f"epoch : {epoch}, mean loss : {mean_loss}, exact match : {exact_match}, mean val_loss : {mean_val_loss}, TER : {TER}")

        for i in range(DISPLAYED_COMP):
            print(f"Predicted token : {preds[i]}, Ground truth token : {gts[i]}")

if __name__ == "__main__":
    main()
