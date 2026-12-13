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
from m2t.train import loading_ALL, evaluate, MAX_STEP_VAL

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

def main(max_step_value=MAX_STEP_VAL):
    p = ArgumentParser()
    p.add_argument("-i", "--ckpt", required=True, type=Path, help="Input file")

    args = p.parse_args()
    ckpt = torch.load(args.ckpt, map_location=DEVICE)

    torch.manual_seed(42)
    vocab, train, synth, voc_len, valid = loading_ALL()

    val_dataset = LineDataset([valid], vocab)
    val_sampler = WidthBucketSampler(val_dataset.widths, max_width_sum=16384, shuffle=True, seed=42)
    val_loader = DataLoader(val_dataset, batch_sampler=val_sampler, collate_fn=collate, num_workers=2, persistent_workers=True, pin_memory=True)

    model = Im2Latex(ckpt["model_hyperparams"]).to(DEVICE)
    model.load_state_dict(torch.load(ckpt["model"], map_location=DEVICE))

    criterion_val = torch.nn.CrossEntropyLoss(ignore_index=Vocab.PAD)

    for epoch in range(max_step_value):
        exact_match, mean_val_loss, TER, preds, gts = evaluate(val_loader, model, vocab, criterion_val)

        print(f"epoch : {epoch}, exact match : {exact_match}, mean val_loss : {mean_val_loss}, TER : {TER}")


if __name__ == "__main__":
    main()




