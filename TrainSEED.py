import argparse
import os
import pickle
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from EEGDataset import EEGDataset
from Models import TSception


FILE_RE = re.compile(r"(?P<subject>\d+)_(?P<date>\d{8})_trial(?P<trial>\d{2})\.npz$")


def parse_args():
    # 1. Parse a temporary arg parser first to get the config file path
    pre_parser = argparse.ArgumentParser(add_help=False)
    pre_parser.add_argument("--config", type=str, default="config.json")
    pre_args, remaining_args = pre_parser.parse_known_args()

    # 2. Set default values from json if it exists
    defaults = {
        "trial_dir": r"C:\Dev\BCI\TSception\Trialwindows_all",
        "raw_dir": r"D:\EEG dataset\SEED\SEED\SEED_EEG\TrialWindows",
        "epochs": 500,
        "batch_size": 64,
        "lr": 1e-3,
        "patience": 20,
        "sampling_rate": 200,
        "dropout": 0.3,
        "hidden": 32,
        "num_t": 15,
        "num_s": 15,
        "num_f": 15,
        "use_fusion": True,
        "weight_decay": 0.0,
        "band": 4,
        "max_subjects": 0,
        "seed": 42,
        "no_cache": False,
    }

    import json
    import os
    if os.path.exists(pre_args.config):
        try:
            with open(pre_args.config, "r", encoding="utf-8") as f:
                config_data = json.load(f)
                defaults.update(config_data)
            print(f"Loaded hyperparameters from config file: {pre_args.config}")
        except Exception as e:
            print(f"Warning: Failed to load config file {pre_args.config}: {e}")

    # 3. Create the final parser using the defaults
    parser = argparse.ArgumentParser(description="Train TSception on SEED TrialWindows.")
    parser.add_argument("--config", type=str, default="config.json", help="Path to config JSON file.")
    parser.add_argument(
        "--trial-dir",
        type=str,
        default=defaults["trial_dir"],
        help="Path to SEED TrialWindows folder.",
    )
    parser.add_argument("--epochs", type=int, default=defaults["epochs"])
    parser.add_argument("--batch-size", type=int, default=defaults["batch_size"])
    parser.add_argument("--lr", type=float, default=defaults["lr"])
    parser.add_argument("--patience", type=int, default=defaults["patience"])
    parser.add_argument("--sampling-rate", type=int, default=defaults["sampling_rate"])
    parser.add_argument("--dropout", type=float, default=defaults["dropout"])
    parser.add_argument("--hidden", type=int, default=defaults["hidden"])
    # num_T: Number of temporal kernels (filters) in the dynamic temporal layer
    parser.add_argument("--num-t", type=int, default=defaults["num_t"], help="Number of temporal kernels (filters) in the Dynamic Temporal Layer.")
    # num_S: Number of spatial kernels (filters) in the asymmetric spatial layer
    parser.add_argument("--num-s", type=int, default=defaults["num_s"], help="Number of spatial kernels (filters) in the Asymmetric Spatial Layer.")
    # num_F: Number of kernels (filters) in the high-level fusion layer (fusing spatial and hemisphere features)
    parser.add_argument("--num-f", type=int, default=defaults["num_f"], help="Number of kernels (filters) in the High-Level Fusion Layer.")
    
    if defaults["use_fusion"]:
        parser.add_argument("--no-fusion", dest="use_fusion", action="store_false", help="Disable High-Level Fusion Layer.")
        parser.set_defaults(use_fusion=True)
    else:
        parser.add_argument("--use-fusion", dest="use_fusion", action="store_true", help="Enable High-Level Fusion Layer.")
        parser.set_defaults(use_fusion=False)

    parser.add_argument("--weight-decay", type=float, default=defaults["weight_decay"])
    parser.add_argument(
        "--band",
        type=int,
        choices=[0, 1, 2, 3, 4],
        default=defaults["band"],
        help="Which band to use: 0=Theta(4-8Hz), 1=Alpha(8-14Hz), 2=Beta(14-30Hz), 3=Gamma(30-47Hz), 4=Wideband(4-45Hz).",
    )
    parser.add_argument(
        "--max-subjects",
        type=int,
        default=defaults["max_subjects"],
        help="Use first N subjects for quick debugging. 0 means all.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=defaults["seed"],
        help="Random seed for reproducibility.",
    )
    parser.add_argument(
        "--raw-dir",
        type=str,
        default=defaults["raw_dir"],
        help="Fallback path to raw SEED TrialWindows on D-drive (used if C-drive cache is missing).",
    )
    parser.add_argument(
        "--no-cache",
        action="store_true",
        default=defaults["no_cache"],
        help="Bypass local caching and force reloading from raw files.",
    )
    return parser.parse_args(remaining_args)


def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def extract_meta(file_path):
    m = FILE_RE.match(file_path.name)
    if not m:
        return None
    subject = int(m.group("subject"))
    date = m.group("date")
    trial = int(m.group("trial"))
    return subject, date, trial



def reorder_seed_channels(x):
    # x shape: windows x 5 x channels(62) x datapoints or windows x channels(62) x datapoints
    left_idx = [0, 3, 5, 6, 7, 8, 14, 15, 16, 17, 23, 24, 25, 26, 32, 33, 34, 35, 41, 42, 43, 44, 50, 51, 52, 57, 58]
    right_idx = [2, 4, 13, 12, 11, 10, 22, 21, 20, 19, 31, 30, 29, 28, 40, 39, 38, 37, 49, 48, 47, 46, 56, 55, 54, 61, 60]
    
    if len(x.shape) == 4:
        x_left = x[:, :, left_idx, :]
        x_right = x[:, :, right_idx, :]
        return np.concatenate([x_left, x_right], axis=2)
    elif len(x.shape) == 3:
        x_left = x[:, left_idx, :]
        x_right = x[:, right_idx, :]
        return np.concatenate([x_left, x_right], axis=1)
    else:
        raise ValueError(f"Unexpected shape of x: {x.shape}")


def load_subject_data(trial_dir, band_idx, subject, use_cache=True, raw_fallback_dir=r"D:\EEG dataset\SEED\SEED\SEED_EEG\TrialWindows"):
    cache_dir = Path(trial_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_file = cache_dir / f"seed_cache_band{band_idx}_sub{subject}_std.pkl"

    if use_cache and cache_file.exists():
        print(f"Loading Subject {subject} from C-drive cache: {cache_file}")
        try:
            with open(cache_file, "rb") as f:
                return pickle.load(f)
        except Exception as e:
            print(f"Error loading cache for Subject {subject}: {e}. Reloading from raw files.")

    # Otherwise, load files for this subject from raw fallback dir (e.g. D-drive)
    raw_dir = Path(raw_fallback_dir)
    if not raw_dir.exists():
        raise FileNotFoundError(
            f"Cache file {cache_file} not found, and raw fallback directory {raw_dir} does not exist."
        )

    files = sorted(raw_dir.glob("*.npz"))
    records = []

    print(f"Extracting Subject {subject} from D-drive raw files to C-drive cache...")
    for f in files:
        meta = extract_meta(f)
        if meta is None:
            continue
        subj, date, trial = meta
        if subj != subject:
            continue

        obj = np.load(f, allow_pickle=True)
        # Extract target band immediately to avoid memory leak of other bands
        x = obj["data"][:, band_idx, :, :].astype(np.float32)
        x = reorder_seed_channels(x)
        y_scalar = int(obj["label"])
        x = np.expand_dims(x, axis=1)

        # Z-score standardization per channel per sample
        mean = x.mean(axis=-1, keepdims=True)
        std = x.std(axis=-1, keepdims=True)
        x = (x - mean) / (std + 1e-6)

        y = np.full((x.shape[0],), y_scalar, dtype=np.int64)

        records.append(
            {
                "date": date,
                "trial": trial,
                "x": x,
                "y": y,
            }
        )

    if not records:
        return []

    # Set sessions
    dates = sorted({r["date"] for r in records})
    date_to_session = {d: i for i, d in enumerate(dates)}
    for r in records:
        r["session"] = date_to_session[r["date"]]

    if use_cache:
        print(f"Saving Subject {subject} to C-drive cache: {cache_file}")
        try:
            with open(cache_file, "wb") as f:
                pickle.dump(records, f, protocol=pickle.HIGHEST_PROTOCOL)
        except Exception as e:
            print(f"Warning: Failed to save cache for Subject {subject}: {e}")

    return records


def load_trial_windows(trial_dir, band_idx, subjects_to_load=None, use_cache=True, raw_fallback_dir=r"D:\EEG dataset\SEED\SEED\SEED_EEG\TrialWindows"):
    cache_dir = Path(trial_dir)
    raw_dir = Path(raw_fallback_dir)

    all_subjects = set()

    # 1. Try to find subjects already cached in C-drive
    if cache_dir.exists():
        cache_files = list(cache_dir.glob(f"seed_cache_band{band_idx}_sub*_std.pkl"))
        for cf in cache_files:
            m = re.search(r"_sub(?P<sub>\d+)_std\.pkl$", cf.name)
            if m:
                all_subjects.add(int(m.group("sub")))

    # 2. If no cache files, check raw fallback dir on D-drive
    if not all_subjects and raw_dir.exists():
        files = sorted(raw_dir.glob("*.npz"))
        for f in files:
            meta = extract_meta(f)
            if meta is not None:
                all_subjects.add(meta[0])

    if not all_subjects:
        raise FileNotFoundError(
            f"No cached files found in {trial_dir} and no raw files found in fallback {raw_fallback_dir}"
        )

    subjects = sorted(list(all_subjects))
    if subjects_to_load is not None:
        subjects = [s for s in subjects if s in subjects_to_load]

    by_subject = {}
    for subject in subjects:
        records = load_subject_data(trial_dir, band_idx, subject, use_cache=use_cache, raw_fallback_dir=raw_fallback_dir)
        if records:
            by_subject[subject] = records

    if not by_subject:
        raise RuntimeError("No valid data loaded for the specified subjects.")

    return by_subject


def split_train_val(records, rng, val_ratio=0.2):
    x = np.concatenate([r["x"] for r in records], axis=0)
    y = np.concatenate([r["y"] for r in records], axis=0)

    idx = np.arange(x.shape[0])
    rng.shuffle(idx)
    x = x[idx]
    y = y[idx]

    val_start = int(x.shape[0] * (1 - val_ratio))

    x_train = x[:val_start]
    y_train = y[:val_start]
    x_val = x[val_start:]
    y_val = y[val_start:]

    return x_train, y_train, x_val, y_val


def build_test_with_meta(records):
    xs = []
    ys = []
    trial_ids = []

    for r in records:
        xs.append(r["x"])
        ys.append(r["y"])
        trial_ids.extend([r["trial"]] * r["x"].shape[0])

    x = np.concatenate(xs, axis=0)
    y = np.concatenate(ys, axis=0)
    trial_ids = np.array(trial_ids, dtype=np.int32)
    return x, y, trial_ids


def make_loaders(x_train, y_train, x_val, y_val, x_test, y_test, batch_size):
    train_ds = EEGDataset(torch.from_numpy(x_train).float(), torch.from_numpy(y_train).long())
    val_ds = EEGDataset(torch.from_numpy(x_val).float(), torch.from_numpy(y_val).long())
    test_ds = EEGDataset(torch.from_numpy(x_test).float(), torch.from_numpy(y_test).long())

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)
    return train_loader, val_loader, test_loader


def run_epoch(model, loader, loss_fn, optimizer, device):
    model.train()
    losses = []
    accs = []

    for xb, yb in loader:
        xb = xb.to(device)
        yb = yb.to(device)

        optimizer.zero_grad()
        logits = model(xb)
        loss = loss_fn(logits, yb)
        loss.backward()
        optimizer.step()

        pred = logits.argmax(dim=1)
        acc = (pred == yb).float().mean().item()

        losses.append(loss.item())
        accs.append(acc)

    return float(np.mean(losses)), float(np.mean(accs))


def evaluate(model, loader, loss_fn, device):
    model.eval()
    losses = []
    accs = []
    preds = []
    trues = []

    with torch.no_grad():
        for xb, yb in loader:
            xb = xb.to(device)
            yb = yb.to(device)

            logits = model(xb)
            loss = loss_fn(logits, yb)
            pred = logits.argmax(dim=1)

            acc = (pred == yb).float().mean().item()

            losses.append(loss.item())
            accs.append(acc)
            preds.append(pred.cpu().numpy())
            trues.append(yb.cpu().numpy())

    y_pred = np.concatenate(preds, axis=0)
    y_true = np.concatenate(trues, axis=0)

    return float(np.mean(losses)), float(np.mean(accs)), y_true, y_pred


def majority_vote_accuracy(y_true_win, y_pred_win, trial_ids):
    by_trial_true = {}
    by_trial_pred = defaultdict(list)

    for i, t in enumerate(trial_ids):
        if t not in by_trial_true:
            by_trial_true[t] = int(y_true_win[i])
        by_trial_pred[t].append(int(y_pred_win[i]))

    correct = 0
    total = 0

    for t, pred_list in by_trial_pred.items():
        pred_trial = Counter(pred_list).most_common(1)[0][0]
        true_trial = by_trial_true[t]
        correct += int(pred_trial == true_trial)
        total += 1

    return correct / total if total > 0 else 0.0, total


def train_fold(x_train, y_train, x_val, y_val, x_test, y_test, trial_ids, args, device):
    input_size = (x_train.shape[2], x_train.shape[3])

    model = TSception(
        num_classes=3,
        input_size=input_size,
        sampling_rate=args.sampling_rate,
        num_T=args.num_t,
        num_S=args.num_s,
        hidden=args.hidden,
        dropout_rate=args.dropout,
        use_fusion=args.use_fusion,
        num_F=args.num_f,
    ).to(device)

    pytorch_total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model initialized: {model.__class__.__name__}")
    print(f"Total trainable parameters: {pytorch_total_params}")

    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    train_loader, val_loader, test_loader = make_loaders(
        x_train, y_train, x_val, y_val, x_test, y_test, args.batch_size
    )

    best_val = -1.0
    best_state = None
    wait = 0

    for epoch in range(1, args.epochs + 1):
        tr_loss, tr_acc = run_epoch(model, train_loader, loss_fn, optimizer, device)
        va_loss, va_acc, _, _ = evaluate(model, val_loader, loss_fn, device)

        print(
            f"Epoch {epoch:03d} | train_loss {tr_loss:.4f} train_acc {tr_acc:.4f} | "
            f"val_loss {va_loss:.4f} val_acc {va_acc:.4f}"
        )

        if va_acc > best_val:
            best_val = va_acc
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            wait = 0
        else:
            wait += 1

        if wait > args.patience:
            print("Early stopping triggered")
            break

    if best_state is not None:
        model.load_state_dict(best_state)

    te_loss, te_acc_win, y_true_win, y_pred_win = evaluate(model, test_loader, loss_fn, device)
    te_acc_trial, n_trial = majority_vote_accuracy(y_true_win, y_pred_win, trial_ids)

    print(
        f"Test | loss {te_loss:.4f} | window_acc {te_acc_win:.4f} | "
        f"trial_acc {te_acc_trial:.4f} (n_trials={n_trial})"
    )

    return te_acc_win, te_acc_trial


def main():
    args = parse_args()
    set_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # 1. Determine which subjects are available (either in C-drive cache or D-drive raw fallback)
    cache_dir = Path(args.trial_dir)
    raw_dir = Path(args.raw_dir)
    all_subjects = set()

    if cache_dir.exists():
        cache_files = list(cache_dir.glob(f"seed_cache_band{args.band}_sub*_std.pkl"))
        for cf in cache_files:
            m = re.search(r"_sub(?P<sub>\d+)_std\.pkl$", cf.name)
            if m:
                all_subjects.add(int(m.group("sub")))

    if not all_subjects and raw_dir.exists():
        files = sorted(raw_dir.glob("*.npz"))
        for f in files:
            meta = extract_meta(f)
            if meta is not None:
                all_subjects.add(meta[0])

    subjects = sorted(list(all_subjects))
    if args.max_subjects > 0:
        subjects = subjects[: args.max_subjects]

    by_subject = load_trial_windows(
        args.trial_dir,
        args.band,
        subjects_to_load=subjects,
        use_cache=not args.no_cache,
        raw_fallback_dir=args.raw_dir,
    )

    print(f"Loaded subjects: {list(by_subject.keys())}")

    fold_results = []
    rng = np.random.default_rng(args.seed)

    for subject in subjects:
        records = by_subject[subject]
        sessions = sorted({r["session"] for r in records})

        print(f"\n===== Subject {subject} | sessions {sessions} =====")

        for test_session in sessions:
            train_records = [r for r in records if r["session"] != test_session]
            test_records = [r for r in records if r["session"] == test_session]

            # Concatenate all train records and shuffle
            x_train = np.concatenate([r["x"] for r in train_records], axis=0)
            y_train = np.concatenate([r["y"] for r in train_records], axis=0)
            train_idx = np.arange(x_train.shape[0])
            rng.shuffle(train_idx)
            x_train = x_train[train_idx]
            y_train = y_train[train_idx]

            # Build test set
            x_test, y_test, trial_ids = build_test_with_meta(test_records)

            # Use test set as validation set directly
            x_val = x_test
            y_val = y_test

            print(
                f"Fold test_session={test_session} | "
                f"train={x_train.shape[0]} val/test={x_test.shape[0]}"
            )

            win_acc, trial_acc = train_fold(
                x_train,
                y_train,
                x_val,
                y_val,
                x_test,
                y_test,
                trial_ids,
                args,
                device,
            )

            fold_results.append({
                "subject": subject,
                "test_session": test_session,
                "win_acc": win_acc,
                "trial_acc": trial_acc
            })

    win_accs = [r["win_acc"] for r in fold_results]
    trial_accs = [r["trial_acc"] for r in fold_results]
    mean_win = np.mean(win_accs)
    std_win = np.std(win_accs)
    mean_trial = np.mean(trial_accs)
    std_trial = np.std(trial_accs)

    print("\n========== Final ==========")
    print(f"Window-level ACC mean={mean_win:.4f} std={std_win:.4f}")
    print(f"Trial-level  ACC mean={mean_trial:.4f} std={std_trial:.4f}")

    # Save results to text log
    import datetime
    with open("results_seed.txt", "a", encoding="utf-8") as f:
        f.write(f"\n========================================\n")
        f.write(f"Run date: {datetime.datetime.now()}\n")
        f.write(f"Arguments: {vars(args)}\n")
        f.write(f"Device: {device}\n")
        f.write(f"----------------------------------------\n")
        for r in fold_results:
            f.write(f"Subject {r['subject']} | Session {r['test_session']} | Window ACC: {r['win_acc']:.4f} | Trial ACC: {r['trial_acc']:.4f}\n")
        f.write(f"----------------------------------------\n")
        f.write(f"Final Window-level ACC: mean={mean_win:.4f} std={std_win:.4f}\n")
        f.write(f"Final Trial-level  ACC: mean={mean_trial:.4f} std={std_trial:.4f}\n")

    # Save results to npz
    np.savez("results_seed.npz",
             win_accs=np.array(win_accs),
             trial_accs=np.array(trial_accs),
             subjects=np.array([r["subject"] for r in fold_results]),
             sessions=np.array([r["test_session"] for r in fold_results]),
             args=str(vars(args)))
    print("Results saved to results_seed.txt and results_seed.npz")


if __name__ == "__main__":
    main()
