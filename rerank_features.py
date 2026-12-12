import csv
import json
import math
import os
import re
from collections import Counter

import bm25s
import numpy as np

from finetune_bert import item_text

# what the reranker knows about a song on a turn (missing values are allowed)
FEATURES = {
    "E5": ["E5 score", "E5 rank", "E5 score below the top song"],
    "BM25": ["BM25 score, whole conversation", "BM25 score, latest message"],
    "played songs": ["songs played by its artist", "same artist as the last song", "songs played from its album",
                     "same album as the last song", "E5 similarity to the last song",
                     "average E5 similarity to played songs", "share of its tags on played songs",
                     "years from played songs"],
    "request": ["its title is in the latest message", "its artist is in the latest message",
                "its tags in the latest message", "turn number"],
    "song": ["popularity", "release year"],
    "Last.fm": ["Last.fm listeners"],  # only used with rerank.py --lastfm
}
LASTFM = "Last.fm listeners"
LASTFM_FILE = "lastfm_listeners.csv"  # its counts; a reranker that uses them keeps its own copy
NAMES = [name for names in FEATURES.values() for name in names]
COL = {name: j for j, name in enumerate(NAMES)}


def cores():
    """The job's CPU cores. The cluster sets OMP_NUM_THREADS=1, so LightGBM has to be told."""
    return min(len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count(), 16)


def load_listeners(path):
    """track_id -> Last.fm listeners, from a CSV file with those two columns."""
    with open(path, encoding="utf-8") as f:
        return {row["track_id"]: float(row["listeners"]) for row in csv.DictReader(f)}


def as_list(value):
    return [v for v in (value if isinstance(value, (list, tuple)) else [value]) if v]


def words(text):
    """Lowercase words only, so that "Heart-Shaped Box" and "heart shaped box" match."""
    return " ".join(re.findall(r"\w+", text.lower()))


def titles(track):
    """A song's titles, without endings like "(feat. ...)" or "- Remastered"."""
    return {words(re.split(r" - |\(|\[", name)[0]) or words(name) for name in as_list(track["track_name"])} - {""}


def phrases(text):
    """Every run of 1 to 6 words in a text."""
    w = words(text).split()
    return {" ".join(w[i:j]) for i in range(len(w)) for j in range(i + 1, min(i + 6, len(w)) + 1)}


class SongFeatures:
    def __init__(self, tracks, corpus_types, vectors, listeners=None):
        """tracks: track_id -> its catalog row. vectors: E5's vector for each song, in the same order.
        listeners: track_id -> Last.fm listeners, if the reranker uses them."""
        self.ids, self.songs, self.vectors = list(tracks), list(tracks.values()), vectors
        self.title_of = [titles(s) for s in self.songs]
        self.artist_names = [{words(a) for a in as_list(s["artist_name"])} - {""} for s in self.songs]
        self.artists = [as_list(s["artist_id"]) for s in self.songs]
        self.albums = [as_list(s["album_id"]) for s in self.songs]
        self.tags = [{words(t) for t in as_list(s["tag_list"])} - {""} for s in self.songs]
        tag_songs = Counter(t for ts in self.tags for t in ts)
        self.rarity = {t: math.log(len(self.ids) / n) for t, n in tag_songs.items()}  # a shared rare tag counts more
        self.tag_total = [sum(self.rarity[t] for t in ts) for ts in self.tags]
        self.year = np.array([float(str(s["release_date"])[:4]) if str(s["release_date"] or "")[:4].isdigit()
                              else np.nan for s in self.songs])
        self.popularity = np.array([s["popularity"] or np.nan for s in self.songs], dtype=float)  # 0 means unknown
        self.listeners = np.array([(listeners or {}).get(t, np.nan) for t in self.ids], dtype=float)
        self.bm25_index = bm25s.BM25()
        self.bm25_index.index(bm25s.tokenize([item_text(s, corpus_types) for s in self.songs], show_progress=False),
                              show_progress=False)

    def bm25(self, texts, songs):
        """BM25's score for each of a turn's songs. songs: turns x songs, as positions in the catalog."""
        out = np.zeros(songs.shape, dtype=np.float32)
        one = np.zeros(len(self.ids), dtype=np.float32)
        for a in range(0, len(texts), 256):
            found = self.bm25_index.retrieve(bm25s.tokenize(texts[a:a + 256], show_progress=False), k=len(self.ids),
                                             return_as="tuple", show_progress=False)
            for i, (order, score) in enumerate(zip(found.documents, found.scores), a):
                one[order] = score
                out[i] = one[songs[i]]
        return out

    def table(self, songs, e5, full, latest, played, turn):
        """The features of some turns: turns x songs x features. For each turn:
        songs, e5      E5's best songs, as positions in the catalog, and their scores
        full, latest   the whole conversation, and the latest user message
        played         the songs played so far, oldest first
        turn           the turn number"""
        X = np.full(songs.shape + (len(NAMES),), np.nan, dtype=np.float32)
        X[..., COL["E5 score"]] = e5
        X[..., COL["E5 rank"]] = np.arange(1, songs.shape[1] + 1)
        X[..., COL["E5 score below the top song"]] = e5[:, :1] - e5
        X[..., COL["BM25 score, whole conversation"]] = self.bm25(full, songs)
        X[..., COL["BM25 score, latest message"]] = self.bm25(latest, songs)
        X[..., COL["popularity"]] = self.popularity[songs]
        X[..., COL["release year"]] = self.year[songs]
        X[..., COL[LASTFM]] = self.listeners[songs]
        X[..., COL["turn number"]] = np.array(turn)[:, None]
        for x, row, past, message in zip(X, songs.tolist(), played, latest):
            said = phrases(message)
            x[:, COL["its title is in the latest message"]] = [bool(self.title_of[s] & said) for s in row]
            x[:, COL["its artist is in the latest message"]] = [bool(self.artist_names[s] & said) for s in row]
            x[:, COL["its tags in the latest message"]] = [len(self.tags[s] & said) for s in row]
            if past:  # on turn 1, the rest stays missing
                self.add_played(x, row, past)
        return X

    def add_played(self, x, row, past):
        """The features about the songs played so far, for one turn."""
        artists, albums, tags = self.artists, self.albums, self.tags
        last = past[-1]
        by_artist = Counter(a for s in past for a in set(artists[s]))
        by_album = Counter(a for s in past for a in set(albums[s]))
        x[:, COL["songs played by its artist"]] = [max((by_artist[a] for a in artists[s]), default=0) for s in row]
        x[:, COL["songs played from its album"]] = [max((by_album[a] for a in albums[s]), default=0) for s in row]
        x[:, COL["same artist as the last song"]] = [not set(artists[last]).isdisjoint(artists[s]) for s in row]
        x[:, COL["same album as the last song"]] = [not set(albums[last]).isdisjoint(albums[s]) for s in row]
        similar = self.vectors[row] @ self.vectors[past].T
        x[:, COL["E5 similarity to the last song"]] = similar[:, -1]
        x[:, COL["average E5 similarity to played songs"]] = similar.mean(1)
        heard = set().union(*(tags[s] for s in past))
        x[:, COL["share of its tags on played songs"]] = [
            sum(self.rarity[t] for t in tags[s] & heard) / self.tag_total[s] if self.tag_total[s] else np.nan
            for s in row]
        known = self.year[past][~np.isnan(self.year[past])]
        if len(known):
            x[:, COL["years from played songs"]] = np.abs(self.year[row] - known.mean())


class Reranker:
    """A reranker saved by rerank.py, ready for inference."""

    def __init__(self, folder, tracks, corpus_types, vectors, model):
        import lightgbm as lgb
        settings = json.load(open(os.path.join(folder, "settings.json")))
        self.cols = [COL.get(name) for name in settings["features"]]
        if None in self.cols:
            raise ValueError(f"{folder} was trained with other features; run rerank.py again")
        if settings["corpus_types"] != list(corpus_types):
            raise ValueError(f"{folder} was trained with corpus_types {settings['corpus_types']}")
        if os.path.realpath(settings["model"]) != os.path.realpath(model):
            raise ValueError(f"{folder} was trained for {settings['model']}, but the retriever is {model}")
        self.booster = lgb.Booster(model_file=os.path.join(folder, "reranker.txt"))
        self.depth = settings["depth"]
        self.filter_played = settings.get("filter_played", True)  # False: trained with rerank.py --no_filter
        listeners = load_listeners(os.path.join(folder, LASTFM_FILE)) if LASTFM in settings["features"] else None
        self.features = SongFeatures(tracks, list(corpus_types), vectors, listeners)
        self.index = {t: i for i, t in enumerate(self.features.ids)}
        print(f"Reranking E5's top {self.depth} songs with {folder} ({settings['trees']} trees)", flush=True)

    def top(self, queries, scores, turns, k):
        """The k best songs (track ids) for each turn, leaving out songs already played
        (unless the reranker was trained with --no_filter).
        queries: the whole conversations. scores: E5's scores, turns x songs.
        turns: a dict for each turn, with user_query, played (track ids) and turn_number."""
        scores = np.array(scores, dtype=np.float32)
        played = [[self.index[t] for t in turn["played"] if t in self.index] for turn in turns]
        for row, past in zip(scores, played):
            if self.filter_played:
                row[past] = -10
        songs = np.argsort(-scores, axis=1, kind="stable")[:, :self.depth]
        X = self.features.table(songs, np.take_along_axis(scores, songs, axis=1), queries,
                                [turn["user_query"] for turn in turns], played,
                                [turn["turn_number"] for turn in turns])
        new = self.booster.predict(X[..., self.cols].reshape(-1, len(self.cols)), num_threads=cores()).reshape(songs.shape)
        best = np.argsort(-new, axis=1, kind="stable")[:, :k]  # on a tie, E5's order wins
        return [[self.features.ids[s] for s in row] for row in np.take_along_axis(songs, best, axis=1)]
