import os
from argparse import ArgumentParser
from datetime import datetime
from pathlib import Path
import math

import torch
from torch.utils.data import DataLoader

from m2t.data import LineDataset, WidthBucketSampler, collate, MATHWRITING
from m2t.vocab import Vocab
from m2t.model import Im2Latex

ENABLED = torch.cuda.is_available()

HEURE = datetime.now()
HEURE = HEURE.strftime("%Y%m%d_%H%M%S")

ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT / "models"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

NUM_EPOCH = 10
MAX_STEP = math.inf
MAX_STEP_VAL = 30
DISPLAYED_COMP = 4
PERCENT_WARMUP = 5 / 100


def loading_ALL():
    vocab = Vocab.load(MATHWRITING / "vocab.json")
    voc_len = len(vocab)
    train = MATHWRITING / "train.jsonl"
    synth = MATHWRITING / "synthetic.jsonl"
    valid = MATHWRITING / "valid.jsonl"
    return vocab, train, synth, voc_len, valid


def train_one_epoch(optimizer, criterion, model, loader, scheduler, epoch):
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

        with torch.autocast(DEVICE, dtype=torch.bfloat16, enabled=ENABLED):
            logits = model(images, widths, tgt_in)
            loss = criterion(logits.flatten(0, 1), tgt_out.flatten(0, -1))

        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1)
        optimizer.step()
        scheduler.step()

        if step % 200 == 0:
            print(f"epoch : {epoch}, step : {step}/{len(loader)}, loss : {loss.item()}, grad_norm : {grad_norm.item()}, learning rate : {scheduler.get_last_lr()[0]}")

        total_loss += loss.item()
        count += 1

    mean_loss = total_loss / count

    return mean_loss, count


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

        with torch.autocast(DEVICE, dtype=torch.bfloat16, enabled=ENABLED):
            logits = model(images, widths, tgt_in)
            loss = criterion(logits.flatten(0, 1), tgt_out.flatten(0, -1))

            greedy_decoded = model.greedy_decode(images, widths, Vocab.BOS, Vocab.EOS)

        cumulated_loss += loss.item()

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


def save_checkpoint(dic, path):
    torch.save(dic, f"{path}.pt.tmp")
    os.replace(MODEL_DIR / f"{path}.pt.tmp", MODEL_DIR / f"{path}.pt")


def main():
    p = ArgumentParser()
    p.add_argument("--resume", type=Path, default=None)

    args = p.parse_args()

    if args.resume is not None:
        ckpt = torch.load(args.resume, map_location=DEVICE)
        SAVE_DIR = args.resume.resolve().parent

    else:
        SAVE_DIR = MODEL_DIR / HEURE
        Path.mkdir(SAVE_DIR, parents=True, exist_ok=True)

    torch.manual_seed(42)
    vocab, train, synth, voc_len, valid = loading_ALL()

    train_dataset = LineDataset([train, synth], vocab)
    sampler = WidthBucketSampler(train_dataset.widths, max_width_sum=16384)
    loader = DataLoader(train_dataset, batch_sampler=sampler, collate_fn=collate, num_workers=4, persistent_workers=True, pin_memory=True)

    total_step = min(MAX_STEP, len(loader)) * NUM_EPOCH

    warmup = int(total_step * PERCENT_WARMUP)
    if warmup < 1 or warmup > total_step - 1:
        raise ValueError("warmup should be in range ]0,total_step[")

    val_dataset = LineDataset([valid], vocab)
    val_sampler = WidthBucketSampler(val_dataset.widths, max_width_sum=16384, shuffle=True, seed=42)
    val_loader = DataLoader(val_dataset, batch_sampler=val_sampler, collate_fn=collate, num_workers=2, persistent_workers=True, pin_memory=True)

    model = Im2Latex(voc_len).to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.01)
    criterion_train = torch.nn.CrossEntropyLoss(ignore_index=Vocab.PAD, label_smoothing=0.1)
    criterion_val = torch.nn.CrossEntropyLoss(ignore_index=Vocab.PAD)

    if args.resume is not None:
        model.load_state_dict(ckpt["model"])

    def _scheduleRate(step):
        if step < warmup:
            return (step + 1) / warmup
        else:
            p = (step - warmup) / (total_step - warmup)
            return 1/2 * (1 + math.cos(math.pi * p))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _scheduleRate)

    last_epoch = 0
    global_step = 0
    best_loss = math.inf

    if args.resume is not None:
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        last_epoch = ckpt["last_epoch"]
        global_step = ckpt["global_step"]
        best_loss = ckpt["best_loss"]
        warmup = ckpt["warmup"]
        total_step = ckpt["total_step"]
        if ckpt["num_epoch"] != NUM_EPOCH:
            raise ValueError("Saved max epoch must be equal to NUM_EPOCH, \n"
                             f"Saved max epoch : {ckpt['num_epoch']}, NUM_EPOCH : {NUM_EPOCH} \n")

    for epoch in range(last_epoch, NUM_EPOCH):
        sampler.set_epoch(epoch)
        mean_loss, count = train_one_epoch(optimizer, criterion_train, model, loader, scheduler, epoch)
        exact_match, mean_val_loss, TER, preds, gts = evaluate(val_loader, model, vocab, criterion_val)

        global_step += count
        last_epoch = epoch + 1
        is_best = min(best_loss, mean_val_loss) < best_loss

        best_loss = min(best_loss, mean_val_loss)

        full_dic = {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "last_epoch": last_epoch,
            "global_step": global_step,
            "model_hyperparams": model.hyperparams,
            "scheduler": scheduler.state_dict(),
            "total_step": total_step,
            "num_epoch": NUM_EPOCH,
            "warmup": warmup,
            "best_loss": best_loss,
        }

        if is_best:
            save_checkpoint(full_dic, SAVE_DIR / "best")

        save_checkpoint(full_dic, SAVE_DIR / "last")


        print(f"epoch : {epoch}, mean loss : {mean_loss}, exact match : {exact_match}, mean val_loss : {mean_val_loss}, TER : {TER}")

        for i in range(DISPLAYED_COMP):
            print(f"Predicted token : {preds[i]}, Ground truth token : {gts[i]}")

if __name__ == "__main__":
    main()
