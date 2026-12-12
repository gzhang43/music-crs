"""Rerank a fine-tuned retriever's songs with LightGBM (LambdaMART). No E5 retraining, no Llama.
"""
import argparse
import copy
import json
import os
import random
import shutil
from collections import namedtuple
from types import SimpleNamespace

import lightgbm as lgb
import numpy as np
import torch
import yaml
from datasets import concatenate_datasets, load_dataset
from transformers import AutoModel, AutoTokenizer

from finetune_bert import build_examples, encode_all, item_text, left_out
from rerank_features import COL, FEATURES, LASTFM, LASTFM_FILE, NAMES, SongFeatures, cores, load_listeners

# the devset's share of turns by how often the correct song is a training answer
MIX = [("0 (unseen)", 0, 0, 3152), ("1-3", 1, 3, 2228), ("4-15", 4, 15, 1705), ("16+", 16, 10**9, 915)]
# ... and by whether its artist was already played
ARTIST_MIX = {"turn 1": 1000, "artist already played": 3223, "new artist (turns 2-8)": 3777}

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--model", required=True, help="folder of the fine-tuned model")
p.add_argument("--label", required=True, help="run name, e.g. e5fthn1")
p.add_argument("--config", default="config/llama1b_bert_devset_ls6.yaml")
p.add_argument("--depth", type=int, default=200, help="E5 songs to rerank")
p.add_argument("--trees", type=int, nargs="+", default=[25, 50, 100, 200, 400], help="numbers of trees to try")
p.add_argument("--leaves", type=int, nargs="+", default=[15], help="num_leaves values to try (default: 15 only)")
p.add_argument("--min_leaf", type=int, nargs="+", default=[50],
               help="min_data_in_leaf values to try (default: 50 only)")
p.add_argument("--folds", type=int, default=5)
p.add_argument("--lastfm", help="CSV file of Last.fm listeners, to use them as a feature")
p.add_argument("--seeds", type=int, default=5,
               help="random seeds for comparing with and without Last.fm, and for the learning curve")
p.add_argument("--fold_models", nargs="+", default=[], metavar="DIR",
               help="E5s trained with --leave_out, to train the reranker on the sessions they left out")
p.add_argument("--learning_curve", type=int, nargs="+", metavar="N",
               help="only test the reranker with this many training sessions, e.g. 60 120 180 240")
p.add_argument("--no_filter", action="store_true",
               help="keep songs already played among E5's songs (an ablation); the saved name gets 'nofilt'")
p.add_argument("--force", action="store_true", help="score the devset even if the held-out gain isn't clear")
p.add_argument("--max_length", type=int, default=256, help="must match training")
p.add_argument("--item_tags", type=int, default=0, help="E5's tags; must match training")
p.add_argument("--query_prefix", default="query: ", help="must match training")
p.add_argument("--item_prefix", default="passage: ", help="must match training")
p.add_argument("--val_sessions", type=int, default=300, help="as in finetune_bert.py")
p.add_argument("--split_seed", type=int, default=42, help="as in finetune_bert.py")
p.add_argument("--max_sessions", type=int, default=None, help="for quick tests")
p.add_argument("--out_dir", default="exp/inference/devset")
p.add_argument("--save_dir", default="exp/reranker", help="where the trained reranker goes")
args = p.parse_args()
if args.fold_models and args.learning_curve:
    p.error("--fold_models can't be combined with --learning_curve")
PARAMS = dict(objective="lambdarank", learning_rate=0.05, num_leaves=15, min_data_in_leaf=50, feature_fraction=0.8,
              lambda_l2=1.0, seed=0, deterministic=True, force_row_wise=True, num_threads=cores(),
              verbosity=-1)
USUAL_SHAPE = (PARAMS["num_leaves"], PARAMS["min_data_in_leaf"])
SHAPES = [(a, b) for a in dict.fromkeys(args.leaves) for b in dict.fromkeys(args.min_leaf)]  # tree shapes to try
grid = SHAPES != [USUAL_SHAPE]

oof = ("oof" + (str(len(args.fold_models)) if len(args.fold_models) > 1 else "")) if args.fold_models else ""
name = args.label + ("grid" if grid else "") + oof + ("lastfm" if args.lastfm else "") \
    + ("nofilt" if args.no_filter else "")  # for what this script saves
FILTERED = "played songs kept (--no_filter)" if args.no_filter else "played songs filtered out"


class Setting(namedtuple("Setting", "leaves min_leaf trees")):
    """What is picked by cross-validation: the trees' shape and how many there are."""

    def __str__(self):
        return f"{self.leaves} leaves, {self.min_leaf} per leaf, {self.trees} trees" if grid else f"{self.trees} trees"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
cfg = yaml.safe_load(open(args.config))
corpus_types = cfg["corpus_types"]
meta = load_dataset(cfg["item_db_name"])
tracks = {r["track_id"]: r for r in concatenate_datasets([meta[s] for s in cfg["track_split_types"]])}
ids = list(tracks)
index = {t: i for i, t in enumerate(ids)}
train = list(load_dataset(cfg["test_dataset_name"], split="train"))
random.Random(args.split_seed).shuffle(train)
val, train = train[:args.val_sessions], train[args.val_sessions:]
dev = list(load_dataset(cfg["test_dataset_name"], split="test"))
if args.max_sessions:
    val, dev = val[:args.max_sessions], dev[:args.max_sessions]


def songs_by_turn(session):
    return {c["turn_number"]: index[c["content"]] for c in session["conversations"]
            if c["role"] == "music" and c["content"] in index}


answers = np.zeros(len(ids))  # how often each song is a training answer (for the report only, not a feature)
for s in train:
    for x in songs_by_turn(s).values():
        answers[x] += 1


# ---- E5, and what we know about each song ----
print(f"{args.label}: {args.model} + LightGBM {lgb.__version__}, {len(ids):,} songs, reranking the top {args.depth}",
      flush=True)


class E5:
    """A fine-tuned E5 and its vector for every song."""

    def __init__(self, path):
        self.tok = AutoTokenizer.from_pretrained(path, use_fast=True)
        self.model = AutoModel.from_pretrained(path).to(device).eval()
        self.items = encode_all(self.model, self.tok, [item_text(tracks[t], corpus_types, args.item_tags) for t in ids],
                                args.max_length, device, prefix=args.item_prefix)


e5 = E5(args.model)
listeners = load_listeners(args.lastfm) if args.lastfm else {}
features = SongFeatures(tracks, corpus_types, e5.items.cpu().numpy(), listeners)
if args.lastfm:
    known = int(np.isfinite(features.listeners).sum())
    print(f"Last.fm listeners for {known:,} of {len(ids):,} songs", flush=True)
    if not known:
        raise SystemExit(f"{args.lastfm} has none of the catalog's songs")


class Turns:
    """Every turn of some sessions, with E5's best songs for it (songs) and their features (X)."""

    def __init__(self, sessions, e5, features):
        self.key, gold, self.played, session, latest = [], [], [], [], []
        for i, s in enumerate(sessions):
            by_turn = songs_by_turn(s)
            for t in sorted(by_turn):
                self.key.append((s["session_id"], s["user_id"], t))
                gold.append(by_turn[t])
                self.played.append([by_turn[u] for u in sorted(by_turn) if u < t])
                session.append(i)
                latest.append(next(c["content"] for c in s["conversations"] if c["turn_number"] == t))
        examples, _, _ = build_examples(sessions, tracks, corpus_types)
        assert [index[g] for _, g in examples] == gold, "turns out of order"
        self.gold, self.session = np.array(gold), np.array(session)
        self.full, self.latest = [q for q, _ in examples], latest
        self.find_songs(e5)
        self.hit = self.songs == self.gold[:, None]  # the correct song among E5's
        self.X = features.table(self.songs, self.e5, self.full, self.latest, self.played,
                                [t for _, _, t in self.key])

    def find_songs(self, e5):
        """E5's best songs for each turn, without the played ones (unless --no_filter), and their scores."""
        q = encode_all(e5.model, e5.tok, self.full, args.max_length, device, batch_size=128, prefix=args.query_prefix)
        found, scores = [], []
        for a in range(0, len(q), 256):
            sim = q[a:a + 256] @ e5.items.T
            for i in range(len(sim)):
                if self.played[a + i] and not args.no_filter:
                    sim[i, self.played[a + i]] = -10
            top = sim.topk(args.depth, dim=1)
            found.append(top.indices.cpu().numpy())
            scores.append(top.values.cpu().numpy())
        self.songs, self.e5 = np.concatenate(found), np.concatenate(scores)


def ndcg(turns, top, at=20):
    """nDCG@20 of each turn. There is one correct song, so it's 1 / log2(its rank + 1)."""
    return ((top[:, :at] == turns.gold[:, None]) / np.log2(np.arange(2, at + 2))).sum(1)


def in_group(turns, lo, hi):
    n = answers[turns.gold]
    return (n >= lo) & (n <= hi)


def interval(turns, diff):
    """95% interval of the mean difference, resampling whole sessions."""
    total, count = np.bincount(turns.session, weights=diff), np.bincount(turns.session)
    draw = np.random.default_rng(0).integers(0, len(total), size=(10_000, len(total)))
    return np.percentile(total[draw].sum(1) / np.maximum(count[draw].sum(1), 1), [2.5, 97.5])


# ---- the reranker ----
def fit(turns, rows, cols, setting, seed=0):
    """Train on some turns. Turns where E5 didn't find the correct song teach nothing, so they're skipped."""
    rows = rows[turns.hit[rows].any(1)]
    data = lgb.Dataset(turns.X[rows][..., cols].reshape(-1, len(cols)), label=turns.hit[rows].ravel().astype(int),
                       group=[args.depth] * len(rows))
    params = {**PARAMS, "num_leaves": setting.leaves, "min_data_in_leaf": setting.min_leaf, "seed": seed}
    return lgb.train(params, data, num_boost_round=setting.trees)


def rerank(reranker, turns, rows, cols, setting):
    """The reranker's 20 best songs for some turns. On a tie, E5's order wins."""
    score = reranker.predict(turns.X[rows][..., cols].reshape(-1, len(cols)), num_iteration=setting.trees)
    order = np.argsort(-score.reshape(len(rows), -1), axis=1, kind="stable")[:, :20]
    return np.take_along_axis(turns.songs[rows], order, axis=1)


def split(turns, rows, k, seed):
    """Split turns into k folds, keeping each session whole: yields (rest, fold)."""
    sessions = np.unique(turns.session[rows])
    fold = np.zeros(turns.session.max() + 1, dtype=int)
    fold[np.random.default_rng(seed).permutation(sessions)] = np.arange(len(sessions)) % k
    for f in range(k):
        yield rows[fold[turns.session[rows]] != f], rows[fold[turns.session[rows]] == f]


def pick(turns, rows, cols, shapes=None, show=None):
    """The setting with the highest nDCG@20, by 4-fold cross-validation on these turns only: every tree shape
    (num_leaves, min_data_in_leaf) in shapes, each with every number of trees in --trees. With only the usual
    shape, this picks just the number of trees, exactly as before. show: a title, to print every score."""
    shapes = shapes or SHAPES
    total = np.zeros((len(shapes), len(args.trees)))
    for rest, fold in split(turns, rows, 4, seed=1):
        for i, (leaves, min_leaf) in enumerate(shapes):
            reranker = fit(turns, rest, cols, Setting(leaves, min_leaf, max(args.trees)))
            for j, n in enumerate(args.trees):
                top = np.full((len(turns.gold), 20), -1)
                top[fold] = rerank(reranker, turns, fold, cols, Setting(leaves, min_leaf, n))
                total[i, j] += ndcg(turns, top).sum()
    i, j = np.unravel_index(int(total.argmax()), total.shape)  # on a tie, the first in the list
    if show and len(shapes) > 1:
        print(f"  {show}: nDCG@20 by 4-fold cross-validation, {len(np.unique(turns.session[rows]))} sessions")
        print(f"  {'leaves':>8}{'per leaf':>10}" + "".join(f"{f'{n} trees':>12}" for n in args.trees))
        for (leaves, min_leaf), row in zip(shapes, total / len(rows)):
            print(f"  {leaves:>8}{min_leaf:>10}" + "".join(f"{x:>12.4f}" for x in row))
    return Setting(*shapes[i], args.trees[j])


def cross_validate(turns, cols, settings, seed=0):
    """The top 20 for every turn, from a reranker that never saw the turn's session. settings: one per fold."""
    top = np.zeros((len(turns.gold), 20), dtype=int)
    for (rest, fold), s in zip(split(turns, np.arange(len(turns.gold)), args.folds, seed=0), settings):
        top[fold] = rerank(fit(turns, rest, cols, s, seed), turns, fold, cols, s)
    return top


def groups(turns):
    """Kinds of turns to report separately."""
    artist = [set(features.artists[g]) for g in turns.gold]
    past = [{a for x in pl for a in features.artists[x]} for pl in turns.played]
    first = np.array([not pl for pl in turns.played])
    heard = np.array([bool(a & b) for a, b in zip(artist, past)])
    return [("all", np.ones(len(turns.gold), dtype=bool)), ("turn 1", first), ("artist already played", heard),
            ("new artist (turns 2-8)", ~heard & ~first)] + [(f"trained on: {name}", in_group(turns, lo, hi))
                                                            for name, lo, hi, _ in MIX]


def reweighted(turns, score):
    """nDCG@20 with the devset's mix of unseen and common songs, and with its mix of repeat and new artists."""
    kind = dict(groups(turns))
    mixes = [[(in_group(turns, lo, hi), n) for _, lo, hi, n in MIX], [(kind[k], n) for k, n in ARTIST_MIX.items()]]
    out = []
    for mix in mixes:
        parts = [(score[m].mean(), n) for m, n in mix if m.any()]
        out.append(sum(x * n for x, n in parts) / sum(n for _, n in parts))
    return out


def table(turns, scores):
    print(f"  {'turns':<26}{'count':>7}" + "".join(f"{name:>12}" for name in scores))
    for label, m in groups(turns):
        print(f"  {label:<26}{m.sum():>7,}" + "".join(f"{s[m].mean() if m.any() else float('nan'):>12.4f}"
                                                      for s in scores.values()))


# ---- 1. the held-out turns ----
held_out = Turns(val, e5, features)
everything = np.arange(len(held_out.gold))
every_col = [COL[n] for n in NAMES if args.lastfm or n != LASTFM]  # the features to use
no_lastfm = [j for j in every_col if NAMES[j] != LASTFM]
final_cols = every_col  # what the saved reranker uses
e5_score = ndcg(held_out, held_out.songs)
print(f"\n1. {len(val)} held-out training sessions ({len(held_out.gold):,} turns), {FILTERED}")
print(f"  E5 alone: nDCG@20 {e5_score.mean():.4f}")
print(f"  E5 has the correct song in its top 20 on {held_out.hit[:, :20].any(1).mean():.1%} of turns, in its top "
      f"{args.depth} on {held_out.hit.any(1).mean():.1%}")
print(f"  The reranker can learn from the {held_out.hit.any(1).sum():,} turns where the top {args.depth} has it",
      flush=True)

# ---- learning curve: would more training data help? ----
def learning_curve(sizes):
    """nDCG@20 of each held-out turn (averaged over the seeds) for each number of training sessions.
    Each seed splits the sessions into folds again and draws the training sessions again."""
    score = {n: np.zeros(len(held_out.gold)) for n in sizes}
    for seed in range(args.seeds):
        rng = np.random.default_rng(seed)
        for rest, fold in split(held_out, everything, args.folds, seed):
            order = rng.permutation(np.unique(held_out.session[rest]))
            if len(order) < max(sizes):
                raise SystemExit(f"--learning_curve: only {len(order)} sessions to train on")
            for n in sizes:  # the smaller sets are inside the larger ones
                rows = rest[np.isin(held_out.session[rest], order[:n])]
                s = pick(held_out, rows, every_col)
                top = np.full((len(held_out.gold), 20), -1)
                top[fold] = rerank(fit(held_out, rows, every_col, s, seed), held_out, fold, every_col, s)
                score[n] += ndcg(held_out, top) / args.seeds
        print(f"  seed {seed + 1} of {args.seeds} done", flush=True)
    return score


if args.learning_curve:
    sizes = sorted(set(args.learning_curve))
    print(f"\nLearning curve: {args.folds}-fold cross-validation, training on part of the other sessions", flush=True)
    curve = learning_curve(sizes)
    print(f"\n  nDCG@20 by number of training sessions (average of {args.seeds} random seeds):")
    table(held_out, {"E5": e5_score, **{str(n): score for n, score in curve.items()}})
    print("\n  Change in nDCG@20:")
    for a, b in dict.fromkeys([*zip(sizes, sizes[1:]), *((n, 2 * n) for n in sizes if 2 * n in sizes)]):
        lo, hi = interval(held_out, curve[b] - curve[a])
        print(f"    {a:>4} -> {b:>4} sessions{' (doubled)' if b == 2 * a else '':<10}  "
              f"{curve[b].mean() - curve[a].mean():+.4f}   [{lo:+.4f}, {hi:+.4f}]")
    raise SystemExit(0)

# ---- 2. cross-validation ----
def pick_by_fold(cols, shapes=None):
    """For each fold of step 2, the setting picked on the other folds only."""
    return [pick(held_out, rest, cols, shapes) for rest, _ in split(held_out, everything, args.folds, seed=0)]


def average(cols, settings):
    """Each held-out turn's nDCG@20 in cross-validation, averaged over the random seeds."""
    return np.mean([ndcg(held_out, cross_validate(held_out, cols, settings, seed)) for seed in range(args.seeds)], 0)


def left_out_turns(path, first):
    """The turns a fold model can be used for: those in the sessions it never trained on. Keeps only the
    turns the reranker can learn from. first: the number to give the first session."""
    info = json.load(open(os.path.join(os.path.dirname(path.rstrip("/")), "metrics.json")))["args"]
    if not info.get("leave_out"):
        raise SystemExit(f"{path} wasn't trained with --leave_out, so its rankings can't be used")
    for setting in ("val_sessions", "split_seed", "item_tags", "max_length", "query_prefix", "item_prefix"):
        if info[setting] != getattr(args, setting):
            raise SystemExit(f"{path} was trained with {setting} {info[setting]!r}, not {getattr(args, setting)!r}")
    sessions = left_out(train, info["leave_out"])
    if args.max_sessions:
        sessions = sessions[:4 * args.max_sessions]
    fold_e5 = E5(path)
    fold_features = copy.copy(features)  # the same, except for E5's song vectors
    fold_features.vectors = fold_e5.items.cpu().numpy()
    turns = Turns(sessions, fold_e5, fold_features)
    found = turns.hit.any(1)
    print(f"  part {info['leave_out']}: {len(sessions):,} sessions, {found.sum():,} turns to learn from. "
          f"E5's nDCG@20 there: {ndcg(turns, turns.songs).mean():.4f}", flush=True)
    return len(sessions), SimpleNamespace(gold=turns.gold[found], session=turns.session[found] + first,
                                          songs=turns.songs[found], hit=turns.hit[found], X=turns.X[found])


train_on, trained_on = held_out, f"all {len(val)} held-out sessions"  # for the final reranker
compared = None  # another reranker this one has to beat: (its name, its score on each turn)

if args.fold_models:
    print(f"\n2. Sessions left out of E5's training (its nDCG@20 should be close to {e5_score.mean():.4f}; much higher "
          "would mean it trained on them)")
    parts, total = [], 0
    for path in args.fold_models:
        size, turns = left_out_turns(path, total)
        parts.append(turns)
        total += size
    train_on = SimpleNamespace(**{key: np.concatenate([vars(part)[key] for part in parts]) for key in vars(parts[0])})
    trained_on = f"{total:,} sessions left out of E5's training"
    usual = average(no_lastfm, pick_by_fold(no_lastfm))
    args.trees += [2 * max(args.trees)]  # more data can support more trees

    def trained_on_more(cols, title):
        """Trained on all the left-out sessions, tested on the held-out ones: (setting, score of each turn)."""
        n = pick(train_on, np.arange(len(train_on.gold)), cols, show=title)
        return n, np.mean([ndcg(held_out, rerank(fit(train_on, np.arange(len(train_on.gold)), cols, n, seed),
                                                 held_out, everything, cols, n)) for seed in range(args.seeds)], 0)

    print(f"\n3. nDCG@20 on the held-out sessions (average of {args.seeds} random seeds)")
    print(f"  usual = trained on {len(val) - len(val) // args.folds} of them and tested on the rest, in turn. "
          f"more = trained on the {total:,} sessions")
    if args.lastfm:
        instead_cols = [j for j in every_col if NAMES[j] != "popularity"]
        n_without, without = trained_on_more(no_lastfm, "more")
        n_added, added = trained_on_more(every_col, "+Last.fm")
        n_instead, instead = trained_on_more(instead_cols, "instead")
        print("  +Last.fm = more, with Last.fm listeners added. instead = more, with Last.fm listeners in place of "
              "the catalog's popularity")
        print(f"  picked: more {n_without}; +Last.fm {n_added}; instead {n_instead}")
        table(held_out, {"E5": e5_score, "usual": usual, "more": without, "+Last.fm": added, "instead": instead})
        print("  Compared with more (the catalog's popularity only):")
        for label, score in (("+Last.fm", added), ("instead", instead)):
            lo, hi = interval(held_out, score - without)
            print(f"    {label:<10}{score.mean() - without.mean():+.4f}, 95% interval [{lo:+.4f}, {hi:+.4f}]")
        if instead.mean() > added.mean():
            most, new_score, final_cols = n_instead, instead, instead_cols
            print("  Going on with instead, which scores higher than +Last.fm")
        else:
            most, new_score = n_added, added
            print("  Going on with +Last.fm, which scores at least as high as instead")
        compared = (f"the reranker trained on {total:,} sessions without Last.fm", without)
    else:
        most, new_score = trained_on_more(every_col, "more")
        print(f"  picked: {most}")
        table(held_out, {"E5": e5_score, "usual": usual, "more": new_score})
        compared = ("the usual reranker", usual)
else:
    settings = pick_by_fold(every_col)
    top = cross_validate(held_out, every_col, settings)
    new_score = ndcg(held_out, top)
    was, now = e5_score > 0, new_score > 0  # is the correct song in the top 20?
    print(f"\n2. {args.folds}-fold cross-validation (picked for each fold: {'; '.join(map(str, settings))})")
    print("  nDCG@20:")
    table(held_out, {"E5": e5_score, "reranked": new_score})
    print(f"  Correct song moved into the top 20 on {(now & ~was).sum():,} turns and out of it on "
          f"{(was & ~now).sum():,}", flush=True)
    if grid:  # did searching the shape help? Same folds, only the number of trees picked
        fixed = ndcg(held_out, cross_validate(held_out, every_col, pick_by_fold(every_col, [USUAL_SHAPE])))
        lo, hi = interval(held_out, new_score - fixed)
        print(f"  Searching {len(SHAPES)} tree shapes vs. always {USUAL_SHAPE[0]} leaves, {USUAL_SHAPE[1]} per leaf: "
              f"nDCG@20 {fixed.mean():.4f} -> {new_score.mean():.4f}: {new_score.mean() - fixed.mean():+.4f}, "
              f"95% interval [{lo:+.4f}, {hi:+.4f}]", flush=True)

    # ---- 3. which features help? ----
    print("\n3. Without each group of features (a drop means the group helps)")
    print(f"  {'without':<16}{'nDCG@20':>9}{'change':>9}   95% interval")
    for group, names in FEATURES.items():
        if group == "Last.fm":
            continue  # compared more carefully below, if it's used at all
        without = ndcg(held_out, cross_validate(held_out, [j for j in every_col if NAMES[j] not in names], settings))
        lo, hi = interval(held_out, without - new_score)
        print(f"  {group:<16}{without.mean():>9.4f}{without.mean() - new_score.mean():>+9.4f}   [{lo:+.4f}, {hi:+.4f}]",
              flush=True)

if args.lastfm and not args.fold_models:
    without, new_score = average(no_lastfm, pick_by_fold(no_lastfm)), average(every_col, settings)
    print(f"\n  With and without Last.fm listeners, nDCG@20 (average of {args.seeds} random seeds):")
    table(held_out, {"E5": e5_score, "without": without, "with": new_score})
    compared = ("the reranker without Last.fm", without)

# ---- 4. is the gain clear? ----
def check(name, old_score):
    """Compare the reranker with something else. Returns the reasons not to trust the gain."""
    lo, hi = interval(held_out, new_score - old_score)
    print(f"  Compared with {name}:")
    print(f"    nDCG@20 {old_score.mean():.4f} -> {new_score.mean():.4f}: {new_score.mean() - old_score.mean():+.4f}, "
          f"95% interval [{lo:+.4f}, {hi:+.4f}]")
    problems = [f"the gain over {name} isn't clear"] if lo <= 0 else []
    for mix, old, new in zip(("unseen and common songs", "repeat and new artists"), reweighted(held_out, old_score),
                             reweighted(held_out, new_score)):
        print(f"    with the devset's mix of {mix}: {old:.4f} -> {new:.4f}: {new - old:+.4f}")
        if new < old:
            problems.append(f"it's worse than {name} with the devset's mix of {mix}")
    return problems


print("\n4. Is the gain clear?")
problems = check("E5", e5_score) + (check(*compared) if compared else [])
if problems and not args.force:
    again = ("GRID=1 " if grid else "") + ("LASTFM=1 " if args.lastfm else "") + ("OOF=... " if args.fold_models else "") \
        + ("NOFILTER=1 " if args.no_filter else "")
    print(f"  Stopping: {', and '.join(problems)}, so the devset wasn't scored.\n"
          f"  To score it anyway: {again}FORCE=1 sbatch run_rerank.slurm")
    raise SystemExit(0)

# ---- 5. score the devset once ----
print("\n5. Final reranker")
n = most if args.fold_models else pick(held_out, everything, final_cols, show=f"all {len(val)} held-out sessions")
reranker = fit(train_on, np.arange(len(train_on.gold)), final_cols, n)
gain = reranker.feature_importance("gain")
print(f"  {n}, trained on {trained_on}")
print("  What it relies on (share of the total gain):")
for j in np.argsort(-gain, kind="stable"):
    print(f"    {gain[j] / max(gain.sum(), 1e-9):>6.1%}  {NAMES[final_cols[j]]}")
folder = os.path.join(args.save_dir, name)
os.makedirs(folder, exist_ok=True)
reranker.save_model(os.path.join(folder, "reranker.txt"))
json.dump({"model": args.model, "depth": args.depth, "trees": n.trees, "num_leaves": n.leaves,
           "min_data_in_leaf": n.min_leaf, "corpus_types": corpus_types, "filter_played": not args.no_filter,
           "features": [NAMES[j] for j in final_cols]}, open(os.path.join(folder, "settings.json"), "w"), indent=2)
if args.lastfm:
    shutil.copy(args.lastfm, os.path.join(folder, LASTFM_FILE))
print(f"  saved the reranker in {folder}", flush=True)
devset = Turns(dev, e5, features)
dev_top = rerank(reranker, devset, np.arange(len(devset.gold)), final_cols, n)
dev_e5 = ndcg(devset, devset.songs)
e5_run = args.label + ("" if args.no_filter else "filt")  # E5 alone, as saved by run_e5.slurm / run_cooc.slurm
path = os.path.join(args.out_dir, f"llama1b_{e5_run}_devset_ls6.json")
if os.path.exists(path):  # E5 alone should match it
    saved = {(r["session_id"], r["turn_number"]): r["predicted_track_ids"] for r in json.load(open(path))}
    saved = np.array([[index.get(t, -1) for t in (saved.get((s, t), []) + [None] * 20)[:20]]
                      for s, _, t in devset.key])
    theirs = ndcg(devset, saved).mean()
    print(f"  Check: E5 alone {dev_e5.mean():.4f}, saved run {e5_run} {theirs:.4f}"
          + ("   <-- WARNING: should match" if abs(dev_e5.mean() - theirs) > 0.002 else ""))
print(f"\n  Devset nDCG@20, {FILTERED}:")
table(devset, {"E5": dev_e5, "reranked": ndcg(devset, dev_top)})

os.makedirs(args.out_dir, exist_ok=True)
out = os.path.join(args.out_dir, f"llama1b_{name}rerank_devset_ls6.json")
json.dump([{"session_id": s, "user_id": u, "turn_number": t, "predicted_track_ids": [ids[i] for i in row],
            "predicted_response": ""} for (s, u, t), row in zip(devset.key, dev_top.tolist())], open(out, "w"))
print(f"saved {out}")
