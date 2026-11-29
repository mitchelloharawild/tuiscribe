"""Small-group merging, speaker changes within a segment, and splitting the text there."""

from datetime import timedelta

import numpy as np
import pytest

from tuiscribe.audio.segmenter import Segmenter, Utterance
from tuiscribe.config import SAMPLE_RATE
from tuiscribe.diarize import Diarizer
from tuiscribe.diarize.cluster import cluster_all, speaker_changes
from tuiscribe.diarize.embed import HOP_S, WINDOW_S, embed_windows
from tuiscribe.output import TranscriptWriter, sidecar_path
from tuiscribe.pipeline import session_words
from tuiscribe.records import Header, Segment, apply_speakers, from_json, split_segment, to_json
from tuiscribe.render import render_records
from tuiscribe.stt import Transcript

from test_diarize import A, B, AmpEmbedder, tone, vec
from test_pipeline_offline import T0

# --- merging small groups -------------------------------------------------------


def test_tiny_group_merges_into_most_similar():
    # two real speakers with a minute each, and one 3 s interjection unlike both
    a, b = np.array([1.0, 0, 0], np.float32), np.array([0, 1.0, 0], np.float32)
    odd = np.array([0.3, 0.4, np.sqrt(0.75)], np.float32)  # cosine 0.3 with a, 0.4 with b
    embs = [a, b] * 6 + [odd]
    durs = [10.0] * 12 + [3.0]
    assert cluster_all(embs, durs, min_group_s=0.0)[-1] == 2  # its own group without merging
    assert cluster_all(embs, durs)[-1] == 1  # merged into the nearer one


def test_short_utterances_do_not_found_groups():
    # three 2 s fragments alike in being unlike both speakers would pool into a group
    a, b = np.array([1.0, 0, 0], np.float32), np.array([0, 1.0, 0], np.float32)
    odd = np.array([0.3, 0.3, np.sqrt(0.82)], np.float32)
    embs = [a, b] * 6 + [odd, a, odd, b, odd]
    durs = [10.0] * 12 + [2.0, 10.0, 2.0, 10.0, 2.0]
    assert cluster_all(embs, durs, found_s=1.0, min_group_s=0.0)[12] == 2
    assert cluster_all(embs, durs, min_group_s=0.0)[12:] == [1, 0, 0, 1, 1]  # previous label


def test_small_groups_kept_in_a_short_session():
    # 2 s each is under 10 s, but a third of what was said: a real speaker
    assert cluster_all([A, B, A], [2.0, 2.0, 2.0]) == [0, 1, 0]


def test_merging_stops_at_one_group():
    assert cluster_all([A, B], [1.5, 1.5], min_group_share=1.0) == [0, 0]


# --- speaker_changes --------------------------------------------------------------


def windows(*voices):
    times = np.arange(len(voices)) * HOP_S
    return times, np.stack(voices)


CENTS = np.stack([A, B])


def test_change_found_at_centre_of_first_window_of_new_voice():
    t, e = windows(A, A, A, B, B, B)
    assert speaker_changes(t, e, CENTS, WINDOW_S) == [(0.0, 0), (3 * HOP_S + WINDOW_S / 2, 1)]


def test_single_window_blip_is_not_a_change():
    t, e = windows(A, A, B, A, A, A)
    assert speaker_changes(t, e, CENTS, WINDOW_S) == [(0.0, 0)]


def test_undecided_windows_are_skipped():
    mid = vec(45)  # equally like both
    t, e = windows(A, A, mid, B, B, mid)
    assert speaker_changes(t, e, CENTS, WINDOW_S) == [(0.0, 0), (3 * HOP_S + WINDOW_S / 2, 1)]
    assert speaker_changes(*windows(mid, mid, mid, mid), CENTS, WINDOW_S) == []


def test_too_few_windows_or_one_group():
    assert speaker_changes(*windows(A, B, B), CENTS, WINDOW_S) == []
    assert speaker_changes(*windows(A, A, B, B, B), CENTS[:1], WINDOW_S) == []


def test_embed_windows_times_and_count():
    emb = AmpEmbedder()
    audio = tone(0.3, int(3.0 * SAMPLE_RATE))
    times, embs = embed_windows(emb, audio, offset=10.0)
    assert list(times) == pytest.approx([10.0, 10.5, 11.0, 11.5])
    assert embs.shape == (4, 2)
    assert len(embed_windows(emb, tone(0.3, SAMPLE_RATE))[0]) == 0  # shorter than one window


# --- Diarizer: splitting a mixed segment ------------------------------------------


def two_voices(n_a, n_b):
    return np.concatenate([tone(0.3, int(n_a * SAMPLE_RATE)), tone(0.6, int(n_b * SAMPLE_RATE))])


def test_final_labels_splits_a_segment_where_the_speaker_changes():
    d = Diarizer(["mic"], embedder=AmpEmbedder())
    t = 0.0
    for amp in (0.3, 0.6, 0.3, 0.6):  # 4 s each: A, B, A, B
        d.label(("mic", t), tone(amp, 4 * SAMPLE_RATE), 4.0)
        t += 5.0
    d.label(("mic", t), two_voices(3, 3), 6.0)  # A then B, labelled B as a whole (louder)
    labels = d.final_labels()
    assert [labels[("mic", s)] for s in (0.0, 5.0, 10.0, 15.0)] == ["Local 1", "Local 2", "Local 1", "Local 2"]
    (turns,) = d.turns.values()
    # the first window holding B starts at 2.0 s (it ends in B at 3.5 s), so the cut is at its centre
    assert turns == [(20.0, 22.75, "Local 1"), (22.75, 26.0, "Local 2")]
    assert labels[("mic", 20.0)] == "Local 2"  # whoever says most of it
    assert sum(1 for _, _, dur in d.groups["mic"]["Local 1"]) == 3


def test_final_labels_no_turns_for_single_speaker_segments():
    d = Diarizer(["mic"], embedder=AmpEmbedder())
    for i, amp in enumerate((0.3, 0.6, 0.3)):
        d.label(("mic", i * 5.0), tone(amp, 4 * SAMPLE_RATE), 4.0)
    d.final_labels()
    assert d.turns == {}


def test_final_labels_splits_segments_embedded_from_saved_audio():
    d = Diarizer(["mic"], embedder=AmpEmbedder())
    segs = [Segment("mic", t, t + 4.0, "x") for t in (0.0, 5.0, 10.0, 15.0)] + [Segment("mic", 20.0, 26.0, "x")]
    clips = {0.0: tone(0.3, 4 * SAMPLE_RATE), 5.0: tone(0.6, 4 * SAMPLE_RATE), 10.0: tone(0.3, 4 * SAMPLE_RATE),
             15.0: tone(0.6, 4 * SAMPLE_RATE), 20.0: two_voices(3, 3)}  # fmt: skip
    d.final_labels(segs, lambda ch, a, b: clips[a])
    assert list(d.turns) == [("mic", 20.0)]


# --- splitting the text -------------------------------------------------------------

WORDS = ((10.0, 10.4, " thanks"), (10.4, 10.8, " but"), (10.8, 11.2, " no"), (11.2, 11.6, " thanks."),
         (12.0, 12.5, " Like"), (12.5, 13.0, " that"))  # fmt: skip
SEG = Segment("mic", 10.0, 13.0, "thanks but no thanks. Like that", speaker="Local 1", words=WORDS)


def test_split_segment_cuts_between_words():
    a, b = split_segment(SEG, [(10.0, 11.7, "A"), (11.7, 13.0, "B")])
    assert (a.start, a.end, a.text, a.speaker) == (10.0, 11.8, "thanks but no thanks.", "A")
    assert (b.start, b.end, b.text, b.speaker) == (11.8, 13.0, "Like that", "B")
    assert a.words == WORDS[:4] and b.words == WORDS[4:]


def test_split_segment_word_goes_to_turn_of_its_midpoint():
    a, b = split_segment(SEG, [(10.0, 11.3, "A"), (11.3, 13.0, "B")])  # " thanks." is 11.2-11.6: B
    assert a.text == "thanks but no" and b.text == "thanks. Like that"


def test_split_segment_all_words_in_one_turn_sets_the_speaker():
    assert split_segment(SEG, [(10.0, 12.9, "A"), (12.9, 13.0, "B")]) == [Segment(**{**SEG.__dict__, "speaker": "A"})]


def test_split_segment_merges_consecutive_turns_of_one_speaker():
    parts = split_segment(SEG, [(10.0, 10.5, "A"), (10.5, 11.0, "A"), (11.0, 13.0, "B")])
    assert [p.speaker for p in parts] == ["A", "B"]


def test_split_segment_needs_matching_words():
    turns = [(10.0, 11.7, "A"), (11.7, 13.0, "B")]
    no_words = Segment("mic", 10.0, 13.0, "thanks", speaker="Local 1")
    assert split_segment(no_words, turns) == [no_words]
    edited = Segment(**{**SEG.__dict__, "text": "thanks but no thanks"})  # words don't match the text
    assert split_segment(edited, turns) == [edited]


def test_apply_speakers_relabels_and_splits():
    other = Segment("mic", 14.0, 15.0, "ok", speaker="Local 2")
    out, n = apply_speakers([SEG, other], {("mic", 10.0): "B", ("mic", 14.0): "Local 2"},
                            {("mic", 10.0): [(10.0, 11.7, "A"), (11.7, 13.0, "B")]})  # fmt: skip
    assert [(s.start, s.speaker) for s in out] == [(10.0, "A"), (11.8, "B"), (14.0, "Local 2")]
    assert n == 1


def test_words_round_trip_and_absent_words_not_written():
    assert from_json(to_json(SEG)) == SEG
    plain = Segment("mic", 1.0, 2.0, "hi")
    assert "words" not in to_json(plain) and from_json(to_json(plain)) == plain


def test_writer_relabel_splits_and_rerenders(tmp_path):
    md = tmp_path / "m.md"
    w = TranscriptWriter(md)
    w.header(Header(T0, {"mic": "m"}, "fake"))
    w.item(SEG)
    assert w.relabel({("mic", 10.0): "B"}, {("mic", 10.0): [(10.0, 11.7, "A"), (11.7, 13.0, "B")]}) == 1
    w.footer(T0 + timedelta(seconds=20), 20.0)
    recs = [from_json(line) for line in sidecar_path(md).read_text().splitlines()]
    assert [r.text for r in recs if isinstance(r, Segment)] == ["thanks but no thanks.", "Like that"]
    assert recs[-1].segments == 2
    assert md.read_text() == render_records(recs)


# --- word times in session seconds ----------------------------------------------------


def test_session_words_use_the_audio_offset_and_stay_in_the_utterance():
    utt = Utterance("mic", 5.0, 7.0, np.zeros(10, np.float32), offset=4.7)
    tr = Transcript("a b c", words=((0.0, 0.5, " a"), (0.5, 1.0, " b"), (2.0, 2.8, " c")))
    assert session_words(tr, utt) == ((5.0, 5.2, " a"), (5.2, 5.7, " b"), (6.7, 7.0, " c"))
    assert session_words(Transcript("a"), utt) is None


def test_utterance_offset_includes_pre_roll():
    W = 512
    seg = Segmenter("mic", pre_roll_s=0.3)
    events = []
    probs = [0.0] * 20 + [0.9] * 20 + [0.0] * 30
    for i, p in enumerate(probs):
        events += seg.push(i * W / 16000, np.zeros(W, np.float32), p)
    (u,) = [e for e in events if isinstance(e, Utterance)]
    assert u.offset == pytest.approx(u.start - 0.3, abs=W / 16000)


def test_split_utterance_offset_is_its_first_window():
    W = 512
    seg = Segmenter("mic", max_utterance_s=5.0)
    events = []
    for i in range(400):
        events += seg.push(i * W / 16000, np.zeros(W, np.float32), 0.9)
    utts = [e for e in events if isinstance(e, Utterance)]
    assert utts[1].offset == utts[1].start
