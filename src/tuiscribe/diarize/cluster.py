"""Speaker clustering on L2-normalised embeddings (cosine similarity).

- `OnlineClusterer`: live labels. Each utterance joins the most similar
  speaker if the similarity reaches `threshold`, otherwise it starts a new
  speaker. Short utterances give unreliable embeddings, so they never start
  or move a speaker: they join one only if clearly similar, else they keep
  the previous label. It can start with `seeds` (known voices): these are
  speakers 0..n-1, which an utterance joins only at `SEED_THRESHOLD` or more,
  so an unknown voice is not taken for a known one.
- `cluster_all`: average-linkage agglomerative clustering over a whole
  session, run once at the end to correct early live decisions. A group with
  too little speech to be a real speaker (a few short interjections whose
  embeddings are noisy) is merged into the group it sounds most like.

- `speaker_changes`: where, inside one utterance, the voice switches to
  another group. In a fast exchange the next person often starts before the
  segmenter sees a pause, so one utterance can hold two people.

`cluster_all` numbers speakers by first appearance (0, 1, ...); the online
clusterer numbers new speakers after its seeds, in order of appearance.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

DEFAULT_THRESHOLD = 0.5
MIN_RELIABLE_S = 1.0
SEED_THRESHOLD = 0.5  # similarity needed to join a known voice (at least `threshold`)
SEED_SECONDS = 30.0  # weight of a known voice against this session's speech
FOUND_S = 2.5  # at the end, only utterances this long found groups (if there are any)
MIN_GROUP_S = 10.0  # speech a final group needs to stand as its own speaker ...
MIN_GROUP_SHARE = 0.05  # ... or this share of the channel's speech, if that is less
CHANGE_MARGIN = 0.1  # a window counts for a group only this far ahead of the next one
CHANGE_RUN = 2  # windows in a row (1 s at a 0.5 s hop) the new voice must hold
MIN_CHANGE_WINDOWS = 4  # fewer windows than this: too short to look for a change


class OnlineClusterer:
    def __init__(
        self,
        threshold: float = DEFAULT_THRESHOLD,
        min_reliable_s: float = MIN_RELIABLE_S,
        seeds: Sequence[np.ndarray] = (),
    ) -> None:
        self.threshold = threshold
        self.min_reliable_s = min_reliable_s
        self.n_seeds = len(seeds)
        # duration-weighted sum of embeddings per speaker; seeds adapt to this session too
        self._sums: list[np.ndarray] = [np.asarray(c, dtype=np.float64) * SEED_SECONDS for c in seeds]
        self._secs: list[float] = [0.0] * len(seeds)  # this session's reliable speech per speaker
        self._last: int | None = None

    @property
    def n_speakers(self) -> int:
        return len(self._sums)

    def centroid(self, k: int) -> np.ndarray:
        return self._sums[k] / np.linalg.norm(self._sums[k])

    def seconds(self, k: int) -> float:
        """This session's reliable speech behind speaker `k`'s voiceprint."""
        return self._secs[k]

    def assign(self, emb: np.ndarray | None, duration: float) -> int:
        reliable = emb is not None and duration >= self.min_reliable_s
        fallback = self._last if self._last is not None else self.n_seeds  # first unknown speaker
        if emb is None:
            return self._remember(fallback)
        if self._sums:
            cents = np.stack([s / np.linalg.norm(s) for s in self._sums])
            sims = cents @ emb
            need = np.full(len(sims), self.threshold)
            need[: self.n_seeds] = max(self.threshold, SEED_THRESHOLD)
            sims = np.where(sims >= need, sims, -np.inf)
            best = int(sims.argmax())
            if np.isfinite(sims[best]):
                if reliable:
                    self._sums[best] = self._sums[best] + emb * duration
                    self._secs[best] += duration
                return self._remember(best)
        if not reliable:  # unlike everyone, but too short to found a speaker
            return self._remember(fallback)
        self._sums.append(emb * duration)
        self._secs.append(duration)
        return self._remember(len(self._sums) - 1)

    def _remember(self, k: int) -> int:
        self._last = k
        return k


def cluster_all(
    embs: list[np.ndarray | None],
    durations: list[float],
    threshold: float = DEFAULT_THRESHOLD,
    min_reliable_s: float = MIN_RELIABLE_S,
    min_group_s: float = MIN_GROUP_S,
    min_group_share: float = MIN_GROUP_SHARE,
    found_s: float = FOUND_S,
) -> list[int]:
    """Cluster utterances of at least `found_s` with AHC (or, if there are none, those
    of at least `min_reliable_s`); attach the rest to their nearest cluster; merge
    groups with less than `min_group_s` of speech (or `min_group_share` of it all,
    if less) into their nearest group. Short utterances are left out of AHC because
    their noisy embeddings, alike in being noisy, otherwise pool into a group."""
    n = len(embs)
    reliable = [i for i in range(n) if embs[i] is not None and durations[i] >= found_s]
    if not reliable:
        reliable = [i for i in range(n) if embs[i] is not None and durations[i] >= min_reliable_s]
    labels = [-1] * n
    if reliable:
        X = np.stack([embs[i] for i in reliable])
        lab = np.array(_ahc(X, threshold))
        for i, k in zip(reliable, lab):
            labels[i] = int(k)
        w = np.array([durations[i] for i in reliable])[:, None]
        cents = np.stack([(X[lab == k] * w[lab == k]).sum(0) for k in range(lab.max() + 1)])
        cents /= np.linalg.norm(cents, axis=1, keepdims=True)
        for i in range(n):
            if labels[i] == -1 and embs[i] is not None:
                sims = cents @ embs[i]
                if sims.max() >= threshold:
                    labels[i] = int(sims.argmax())
    # still unlabelled (no embedding, or unlike everyone): previous label, else the next one, else 0
    for i in range(n):
        if labels[i] == -1 and i > 0:
            labels[i] = labels[i - 1]
    for i in reversed(range(n)):
        if labels[i] == -1:
            labels[i] = labels[i + 1] if i + 1 < n else 0
    labels = _absorb_small(embs, durations, labels, min(min_group_s, min_group_share * sum(durations)))
    return _by_first_appearance(labels)


def _absorb_small(embs: list[np.ndarray | None], durations: list[float], labels: list[int], min_s: float) -> list[int]:
    """Merge the smallest group under `min_s` of speech into the group whose centroid
    is most similar, until none is left (or only one group)."""
    labels = list(labels)
    while True:
        total: dict[int, float] = {}
        for k, d in zip(labels, durations):
            total[k] = total.get(k, 0.0) + d
        small = [k for k in total if total[k] < min_s]
        if not small or len(total) < 2:
            return labels
        k = min(small, key=lambda j: total[j])
        cents = _centroids(embs, durations, labels)
        others = [j for j in total if j != k]
        if k in cents and any(j in cents for j in others):
            target = max((j for j in others if j in cents), key=lambda j: float(cents[j] @ cents[k]))
        else:  # no embedding to compare: the largest group
            target = max(others, key=lambda j: total[j])
        labels = [target if lab == k else lab for lab in labels]


def _centroids(embs: list[np.ndarray | None], durations: list[float], labels: list[int]) -> dict[int, np.ndarray]:
    """Duration-weighted, normalised mean embedding per group (reliable ones if any)."""
    out = {}
    for k in set(labels):
        pairs = [(e, d) for e, d, lab in zip(embs, durations, labels) if lab == k and e is not None]
        pairs = [(e, d) for e, d in pairs if d >= MIN_RELIABLE_S] or pairs
        if pairs:
            c = sum(e * d for e, d in pairs)
            norm = float(np.linalg.norm(c))
            if norm > 0:
                out[k] = c / norm
    return out


def _ahc(X: np.ndarray, threshold: float) -> list[int]:
    """Average linkage on cosine similarity; merge while the best pair is >= threshold."""
    n = len(X)
    S = (X @ X.T).astype(np.float64)
    np.fill_diagonal(S, -np.inf)
    size = np.ones(n)
    owner = np.arange(n)
    for _ in range(n - 1):
        i, j = np.unravel_index(int(np.argmax(S)), S.shape)
        if S[i, j] < threshold:
            break
        merged = (S[i] * size[i] + S[j] * size[j]) / (size[i] + size[j])
        S[i, :] = merged
        S[:, i] = merged
        S[i, i] = -np.inf
        S[j, :] = -np.inf
        S[:, j] = -np.inf
        size[i] += size[j]
        owner[owner == j] = i
    return _by_first_appearance(list(owner))


def _by_first_appearance(labels: list[int]) -> list[int]:
    order: dict[int, int] = {}
    return [order.setdefault(k, len(order)) for k in labels]


def speaker_changes(
    times: np.ndarray,
    embs: np.ndarray,
    centroids: np.ndarray,
    window_s: float,
    margin: float = CHANGE_MARGIN,
    run: int = CHANGE_RUN,
) -> list[tuple[float, int]]:
    """Speaker turns within one utterance from its sliding-window embeddings.

    Each window goes to the most similar of `centroids` if it is `margin` ahead of
    the next best, else to none. A turn starts where `run` windows in a row (not
    counting undecided ones) go to a group other than the current one. Returns
    [(time, group), ...]: the first turn's time is the first window's start; each
    later one is at the centre of the window that starts it. Empty if undecided.
    """
    if len(times) < MIN_CHANGE_WINDOWS or len(centroids) < 2:
        return []
    sims = embs @ centroids.T
    order = np.argsort(-sims, axis=1)
    rows = np.arange(len(sims))
    ahead = sims[rows, order[:, 0]] - sims[rows, order[:, 1]] >= margin
    decided = [(float(t), int(k)) for t, k, ok in zip(times, order[:, 0], ahead) if ok]
    if not decided:
        return []
    turns = [(float(times[0]), decided[0][1])]
    for j, (t, k) in enumerate(decided):
        if k != turns[-1][1] and all(k2 == k for _, k2 in decided[j : j + run]) and len(decided[j : j + run]) == run:
            turns.append((t + window_s / 2, k))
    return turns
