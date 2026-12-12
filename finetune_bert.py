"""Fine-tune the bi-encoder retriever of music-crs-baselines on the TalkPlay training split.

Run from the music-crs-baselines folder, on a GPU node:
    python finetune_bert.py --config config/llama1b_bert_devset_ls6.yaml \\
        --output_dir $WORK/bert-ft
"""
import argparse
import collections
import json
import math
import os
import random
import time

import torch
import torch.nn.functional as F
import yaml
from datasets import concatenate_datasets, load_dataset
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup


def top_tags(tag_list, n):
    """First n tags, lowercased, duplicates removed ("Rock" and "rock" count once).
    Must match patch_bert_tags.py so training and inference see the same text."""
    tags = []
    for tag in tag_list or []:
        tag = tag.strip().lower()
        if tag and tag not in tags:
            tags.append(tag)
    return tags[:n]


def item_text(meta, corpus_types, item_tags=0):
    """What the BERT index encodes for a track (bert.py _stringify_metadata).
    item_tags > 0 appends up to that many tags (BERT_ITEM_TAGS at inference).
    Tags go only into the track text, not into the chat history or Llama's prompt."""
    text = ""
    for ct in corpus_types:
        value = meta[ct]
        if isinstance(value, list):
            value = ", ".join(value)
        text += f"{ct}: {value}\n"
    tags = top_tags(meta.get("tag_list"), item_tags) if item_tags else []
    if tags:
        text += f"tag_list: {', '.join(tags)}\n"
    return text


def history_track_text(meta, corpus_types):
    """How an earlier recommendation appears in the chat history
    (music_catalog.py id_to_metadata). Reproduced exactly, including that a
    plain-string field such as release_date ends up with ', ' between its
    characters, because that is what the model sees at inference time."""
    text = f"track_id: {meta['track_id']}"
    for ct in corpus_types:
        text += f", {ct}: {', '.join(meta[ct] or []).lower()}"
    return text


def build_examples(sessions, tracks, corpus_types):
    """One (query, track_id) pair per session turn, built like
    run_inference_devset.py chat_history_parser + CRS_BASELINE.batch_chat.
    Also returns, per example, the set of all tracks in its session (hard-negative
    mining must not pick those)."""
    examples, session_tracks, skipped = [], [], 0
    for session in sessions:
        conv = session["conversations"]
        in_session = frozenset(c["content"] for c in conv if c["role"] == "music")
        for target in range(1, 9):
            current = [c for c in conv if c["turn_number"] == target]
            if not current:
                continue
            gold = [c["content"] for c in current if c["role"] == "music" and c["content"] in tracks]
            if not gold:  # e.g. "Found track via fuzzy matching: ..." instead of a track id
                skipped += 1
                continue
            lines = []
            for c in conv:
                if c["turn_number"] >= target:
                    continue
                role, content = c["role"], c["content"]
                if role == "music":
                    role = "assistant"
                    if content in tracks:
                        content = history_track_text(tracks[content], corpus_types)
                lines.append(f"{role}: {content}")
            lines.append(f"user: {current[0]['content']}")
            examples.append(("\n".join(lines), gold[0]))
            session_tracks.append(in_session)
    return examples, session_tracks, skipped


def left_out(sessions, part):
    """The sessions in one part of the training set: part "1/5" is every 5th one,
    starting from the first. With --leave_out 1/5 the model never trains on these, so
    its rankings there are realistic, and rerank.py can train on them."""
    k, n = map(int, part.split("/"))
    if not 1 <= k <= n or n < 2:
        raise ValueError(f"--leave_out must be like 1/5, not {part}")
    return sessions[k - 1::n]


def mean_pool(hidden, mask):
    mask = mask.unsqueeze(-1).float()
    pooled = (hidden.float() * mask).sum(1) / mask.sum(1).clamp(min=1e-9)
    return F.normalize(pooled, p=2, dim=1)


def tokenize(tok, texts, max_length, prefix=""):
    """Tokenize like bert.py. With a prefix (e5 expects "query: " / "passage: "),
    the prefix is kept even when left truncation cuts the start of a long
    conversation. Must match patch_bert_prefix.py."""
    if not prefix:
        return tok(texts, padding=True, truncation=True, max_length=max_length, return_tensors="pt")
    # Only plain tokenizer calls, so it works across transformers versions.
    # lead = tokens up to the end of the prefix ([CLS] query :); a text that is
    # too long keeps those plus its last tokens (the latest turns, and [SEP]).
    pre = tok(prefix, add_special_tokens=False)["input_ids"]
    with_special = tok(prefix)["input_ids"]
    lead = next(i for i in range(len(with_special)) if with_special[i:i + len(pre)] == pre) + len(pre)
    rows = []
    for ids in tok([prefix + t for t in texts])["input_ids"]:
        if len(ids) > max_length:
            ids = ids[:lead] + ids[len(ids) - (max_length - lead):]
        rows.append(ids)
    input_ids = torch.full((len(rows), max(map(len, rows))), tok.pad_token_id, dtype=torch.long)
    attention_mask = torch.zeros_like(input_ids)
    for i, ids in enumerate(rows):
        input_ids[i, :len(ids)] = torch.tensor(ids)
        attention_mask[i, :len(ids)] = 1
    return {"input_ids": input_ids, "attention_mask": attention_mask}


def embed(model, tok, texts, max_length, device, bf16, prefix=""):
    enc = {k: v.to(device) for k, v in tokenize(tok, texts, max_length, prefix).items()}
    with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=bf16):
        hidden = model(**enc).last_hidden_state
    return mean_pool(hidden, enc["attention_mask"])


@torch.no_grad()
def encode_all(model, tok, texts, max_length, device, batch_size=256, prefix=""):
    # fp32, like the baseline's index build
    return torch.cat([embed(model, tok, texts[i:i + batch_size], max_length, device, bf16=False, prefix=prefix)
                      for i in range(0, len(texts), batch_size)])


@torch.no_grad()
def mine_hard_negatives(miner_path, train, catalog_ids, catalog_texts, session_tracks, args, device):
    """For every training query, the tracks a retriever ranks at positions
    [hn_skip, hn_depth) of the full catalog, leaving out the query's own track and
    every track of its session. Those are wrong answers the model finds plausible.
    The top hn_skip ranks are skipped because there the 'wrong' tracks are often
    fine answers too ("play something upbeat" has many right songs), and training
    against those would teach the model the wrong thing."""
    print(f"Mining hard negatives with {miner_path} (ranks {args.hn_skip}-{args.hn_depth})", flush=True)
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(miner_path, use_fast=True, truncation_side="left")
    miner = AutoModel.from_pretrained(miner_path).to(device).eval()
    items = encode_all(miner, tok, catalog_texts, args.max_length, device, prefix=args.item_prefix)
    queries = encode_all(miner, tok, [q for q, _ in train], args.max_length, device, prefix=args.query_prefix)
    del miner
    if device.type == "cuda":
        torch.cuda.empty_cache()
    top = []
    for i in range(0, len(queries), 1024):
        top += (queries[i:i + 1024] @ items.T).topk(args.hn_depth, dim=1).indices.tolist()
    candidates = []
    for (_, gold), ranked, session in zip(train, top, session_tracks):
        skip = session | {gold}
        candidates.append([catalog_ids[j] for j in ranked[args.hn_skip:] if catalog_ids[j] not in skip])
    sizes = sorted(len(c) for c in candidates)
    print(f"Mined in {(time.time() - t0) / 60:.1f} min; candidates per query: "
          f"median {sizes[len(sizes) // 2]}, min {sizes[0]}", flush=True)
    return candidates


def artist_negatives(train, tracks, session_tracks):
    """For every training query, the other catalog tracks by the same artist(s) as
    its answer, minus every track of its session. Random in-batch negatives almost
    never share the artist, so without these the model never practises picking
    *which* song by an artist the user wants."""
    by_artist = {}
    for track_id, meta in tracks.items():
        by_artist.setdefault(tuple(meta["artist_name"] or []), []).append(track_id)
    candidates = []
    for (_, gold), session in zip(train, session_tracks):
        skip = session | {gold}
        candidates.append([t for t in by_artist.get(tuple(tracks[gold]["artist_name"] or []), []) if t not in skip])
    sizes = sorted(len(c) for c in candidates)
    print(f"Same-artist negatives: {sum(n > 0 for n in sizes) / len(sizes):.1%} of queries have some; "
          f"median {sizes[len(sizes) // 2]} per query", flush=True)
    return candidates


def draw_negatives(pools, n):
    """n distinct tracks, taken in turn from each non-empty pool (starting from a
    random one), so "both" gives half model-mined, half same-artist negatives.
    Fewer than n if the pools run out."""
    pools = [list(p) for p in pools if p]
    random.shuffle(pools)
    for p in pools:
        random.shuffle(p)
    out, seen, i = [], set(), 0
    while len(out) < n and any(pools):
        p = pools[i % len(pools)]
        while p:
            t = p.pop()
            if t not in seen:
                seen.add(t)
                out.append(t)
                break
        i += 1
    return out


def log_frequency(train, hard_negatives, index_of):
    """log of how often each catalog track is expected among the candidates of a
    batch, up to a constant that cancels out in the softmax (the "logQ" of Yi et
    al. 2019). A track is a candidate once per epoch for every query it answers,
    plus its expected number of draws as a hard negative. Counting both keeps the
    two kinds of negatives on one scale."""
    times = collections.Counter(gold for _, gold, _ in train)
    if hard_negatives:
        for _, _, pools in train:
            pools = [p for p in pools if p]
            for p in pools:  # draw_negatives splits the draws evenly over the pools
                share = min(hard_negatives / len(pools), len(p)) / len(p)
                for t in p:
                    times[t] += share
    log_q = torch.zeros(len(index_of))  # tracks that are never a candidate: value unused
    for t, n in times.items():
        log_q[index_of[t]] = math.log(n)
    return log_q


def contrastive_loss(logits, id_idx, all_idx, log_q=None, strength=0.0, one_directional=False):
    """logits: queries x (their answers, then hard negatives), already divided by
    the temperature. id_idx / all_idx: catalog index of each answer / each column.
    one_directional: only query -> track, without the track -> query half."""
    n = len(id_idx)
    if strength:
        # A popular track is a negative far more often than a rare one, so the plain
        # loss pushes it down more than it should. Subtracting log(frequency) makes
        # up for that. Training only: inference still ranks by cosine similarity.
        logits = logits - strength * log_q[all_idx]
    # a track that is the answer for a query must not count as its negative: the same
    # track can be the answer to two queries in one batch, or another query's hard negative
    same = id_idx[:, None] == all_idx[None, :]
    same[:, :n] &= ~torch.eye(n, dtype=torch.bool, device=logits.device)
    logits = logits.masked_fill(same, float("-inf"))
    labels = torch.arange(n, device=logits.device)
    query_to_track = F.cross_entropy(logits, labels)
    if one_directional:
        return query_to_track
    # track -> query direction only over the real answers (logQ cancels out there:
    # it shifts all of a track's scores equally)
    return (query_to_track + F.cross_entropy(logits[:, :n].T, labels)) / 2


@torch.no_grad()
def evaluate(model, tok, val, catalog_ids, catalog_texts, args, device):
    """Full-catalog retrieval on held-out training sessions.
    One relevant track per query, so nDCG@k = 1/log2(rank+2) if rank < k."""
    model.eval()
    items = encode_all(model, tok, catalog_texts, args.max_length, device, prefix=args.item_prefix)
    queries = encode_all(model, tok, [q for q, _ in val], args.max_length, device, prefix=args.query_prefix)
    pos = {t: i for i, t in enumerate(catalog_ids)}
    gold = torch.tensor([pos[t] for _, t in val], device=device)
    ranks = []
    for i in range(0, len(val), 1024):
        scores = queries[i:i + 1024] @ items.T
        gold_scores = scores.gather(1, gold[i:i + 1024, None])
        ranks.append((scores > gold_scores).sum(1))  # 0 = ranked first
    ranks = torch.cat(ranks).float()
    model.train()
    metrics = {f"recall@{k}": (ranks < k).float().mean().item() for k in (1, 10, 20)}
    for k in (10, 20):
        metrics[f"ndcg@{k}"] = ((ranks < k).float() / torch.log2(ranks + 2)).mean().item()
    return {m: round(v, 4) for m, v in metrics.items()}


# ---------------------------------------------------------------------------

def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default="config/llama1b_bert_devset.yaml",
                   help="baseline config; supplies the datasets and corpus_types")
    p.add_argument("--output_dir", required=True)
    p.add_argument("--model", default="bert-base-uncased")
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--warmup", type=float, default=0.1, help="fraction of steps")
    p.add_argument("--temperature", type=float, default=0.05)
    p.add_argument("--max_length", type=int, default=256,
                   help="tokens per text; set BERT_MAX_LENGTH to the same value at inference")
    p.add_argument("--item_tags", type=int, default=0,
                   help="add up to this many tags to each track's text (0 = none, the baseline); "
                        "set BERT_ITEM_TAGS to the same value at inference")
    p.add_argument("--query_prefix", default="",
                   help='text put before every query, e.g. "query: " for e5; '
                        "set BERT_QUERY_PREFIX to the same value at inference")
    p.add_argument("--item_prefix", default="",
                   help='text put before every track, e.g. "passage: " for e5; '
                        "set BERT_ITEM_PREFIX to the same value at inference")
    p.add_argument("--grad_checkpointing", action="store_true",
                   help="recompute activations in the backward pass: same results, much less GPU "
                        "memory, about 30%% slower (for large models at the same batch size)")
    p.add_argument("--hard_negatives", type=int, default=0,
                   help="extra hard negative tracks per query (0 = in-batch negatives only, as before)")
    p.add_argument("--hn_source", choices=["model", "artist", "both"], default="model",
                   help="model: tracks --hn_model ranks highly; artist: other tracks by the answer's "
                        "artist; both: half of each")
    p.add_argument("--hn_model", default=None,
                   help="retriever used to find the hard negatives, e.g. $WORK/e5-ft/best "
                        "(default: the --model being trained). Mined once, before training")
    p.add_argument("--hn_skip", type=int, default=10,
                   help="ignore the miner's top this-many tracks (likely also acceptable answers)")
    p.add_argument("--hn_depth", type=int, default=100,
                   help="sample hard negatives from the miner's ranks hn_skip..hn_depth")
    p.add_argument("--logq", type=float, default=0.0,
                   help="strength of the logQ popularity correction: 0 = off, 1 = standard")
    p.add_argument("--one_directional", action="store_true",
                   help="query -> track loss only (default: symmetric, the average of "
                        "query -> track and track -> query)")
    p.add_argument("--val_sessions", type=int, default=300)
    p.add_argument("--leave_out", metavar="K/N",
                   help="don't train on part K of N of the training sessions, e.g. 1/5, so that "
                        "rerank.py can use them (see left_out)")
    p.add_argument("--max_train_sessions", type=int, default=None, help="for quick tests")
    p.add_argument("--seed", type=int, default=42,
                   help="training randomness: shuffling order, dropout")
    p.add_argument("--split_seed", type=int, default=42,
                   help="which sessions are held out for validation; keep at 42 so reruns with "
                        "another --seed differ only in training randomness")
    args = p.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bf16 = device.type == "cuda"
    os.makedirs(args.output_dir, exist_ok=True)

    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    corpus_types = cfg["corpus_types"]

    # Catalog, same splits the baseline indexes
    meta_ds = load_dataset(cfg["item_db_name"])
    catalog = concatenate_datasets([meta_ds[s] for s in cfg["track_split_types"]])
    tracks = {row["track_id"]: row for row in catalog}
    catalog_ids = list(tracks)
    catalog_texts = [item_text(tracks[t], corpus_types, args.item_tags) for t in catalog_ids]
    text_of = dict(zip(catalog_ids, catalog_texts))
    index_of = {t: i for i, t in enumerate(catalog_ids)}
    print(f"Catalog: {len(catalog_ids)} tracks" + (f", up to {args.item_tags} tags each" if args.item_tags else ""))
    print(f"Example track text:\n{args.item_prefix}{catalog_texts[0]}")
    if args.query_prefix or args.item_prefix:
        print(f"Prefixes: query {args.query_prefix!r}, track {args.item_prefix!r}")

    # Training sessions, split into train / held-out validation by session
    sessions = list(load_dataset(cfg["test_dataset_name"], split="train"))
    random.Random(args.split_seed).shuffle(sessions)
    val_sessions, train_sessions = sessions[:args.val_sessions], sessions[args.val_sessions:]
    if args.leave_out:
        out = {s["session_id"] for s in left_out(train_sessions, args.leave_out)}
        train_sessions = [s for s in train_sessions if s["session_id"] not in out]
        print(f"Left out part {args.leave_out} of the training sessions: {len(out)}")
    if args.max_train_sessions:
        train_sessions = train_sessions[:args.max_train_sessions]
    train, train_session_tracks, skipped = build_examples(train_sessions, tracks, corpus_types)
    val, _, _ = build_examples(val_sessions, tracks, corpus_types)
    print(f"Train: {len(train_sessions)} sessions -> {len(train)} queries "
          f"({skipped} turns skipped: no valid track id)")
    print(f"Validation: {len(val_sessions)} sessions -> {len(val)} queries")

    # per query, one list of candidate negatives per source
    pools = [[] for _ in train]
    if args.hard_negatives and args.hn_source in ("model", "both"):
        mined = mine_hard_negatives(args.hn_model or args.model, train, catalog_ids, catalog_texts,
                                    train_session_tracks, args, device)
        pools = [p + [m] for p, m in zip(pools, mined)]
    if args.hard_negatives and args.hn_source in ("artist", "both"):
        same_artist = artist_negatives(train, tracks, train_session_tracks)
        pools = [p + [a] for p, a in zip(pools, same_artist)]
    train = [(q, t, p) for (q, t), p in zip(train, pools)]

    print("Loss: " + ("one-directional (query -> track)" if args.one_directional
                      else "symmetric (query -> track and track -> query)"), flush=True)
    log_q = None
    if args.logq:
        log_q = log_frequency(train, args.hard_negatives, index_of).to(device)
        print(f"logQ popularity correction on, strength {args.logq:g}", flush=True)

    # Left truncation keeps the *latest* turns (the current request) when a long
    # conversation exceeds max_length. Saved into the tokenizer config, so the
    # baseline's AutoTokenizer.from_pretrained picks it up automatically.
    tok = AutoTokenizer.from_pretrained(args.model, use_fast=True, truncation_side="left")
    model = AutoModel.from_pretrained(args.model).to(device)
    if args.grad_checkpointing:
        model.gradient_checkpointing_enable()
        print("Gradient checkpointing on")
    model.train()

    steps_per_epoch = math.ceil(len(train) / args.batch_size)
    total_steps = steps_per_epoch * args.epochs
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    sched = get_linear_schedule_with_warmup(opt, int(args.warmup * total_steps), total_steps)

    history = []
    base = evaluate(model, tok, val, catalog_ids, catalog_texts, args, device)
    print(f"Before fine-tuning: {base}", flush=True)
    history.append({"epoch": 0, **base})
    best = base["ndcg@20"]

    step, t0 = 0, time.time()
    for epoch in range(1, args.epochs + 1):
        random.shuffle(train)
        running = 0.0
        for i in range(0, len(train), args.batch_size):
            batch = train[i:i + args.batch_size]
            queries = [q for q, _, _ in batch]
            ids = [t for _, t, _ in batch]
            # a fresh random draw of each query's hard negatives every time it is used;
            # every query in the batch is scored against all of them
            neg_ids = [n for _, _, p in batch for n in draw_negatives(p, args.hard_negatives)]
            q = embed(model, tok, queries, args.max_length, device, bf16, prefix=args.query_prefix)
            d = embed(model, tok, [text_of[t] for t in ids + neg_ids], args.max_length, device, bf16,
                      prefix=args.item_prefix)
            logits = q @ d.T / args.temperature        # batch x (batch + hard negatives)
            id_idx = torch.tensor([index_of[t] for t in ids], device=device)
            all_idx = torch.tensor([index_of[t] for t in ids + neg_ids], device=device)
            loss = contrastive_loss(logits, id_idx, all_idx, log_q, args.logq, args.one_directional)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            running += loss.item()
            if step % 100 == 0 or step == total_steps:
                n = step - (epoch - 1) * steps_per_epoch
                print(f"epoch {epoch} step {step}/{total_steps} loss {running / n:.4f} "
                      f"({(time.time() - t0) / 60:.1f} min)", flush=True)

        metrics = evaluate(model, tok, val, catalog_ids, catalog_texts, args, device)
        history.append({"epoch": epoch, **metrics})
        print(f"After epoch {epoch}: {metrics}", flush=True)
        if metrics["ndcg@20"] > best:
            best = metrics["ndcg@20"]
            model.save_pretrained(os.path.join(args.output_dir, "best"))
            tok.save_pretrained(os.path.join(args.output_dir, "best"))
            print(f"  saved new best to {args.output_dir}/best", flush=True)

    with open(os.path.join(args.output_dir, "metrics.json"), "w") as f:
        json.dump({"args": vars(args), "history": history}, f, indent=2)
    if best == base["ndcg@20"]:
        print("Fine-tuning never beat the original model; nothing saved to best/")
    print("Done. Validation history saved to", os.path.join(args.output_dir, "metrics.json"))


if __name__ == "__main__":
    main()
