"""Corpus-cleaning filters with a fake LID predictor (no fastText needed)."""

import pytest

pytest.importorskip("xxhash")

from clean import clean_parallel_corpus, is_noisy, length_ratio_ok, pair_hash
from prep_config import PrepConfig


def test_is_noisy():
    assert is_noisy("see http://example.com for details")
    assert is_noisy("click www.example.com now")
    assert is_noisy("see HTTP://example.com for details")
    assert is_noisy("click WWW.example.com now")
    assert is_noisy("<b>bold</b> text here")
    assert is_noisy("!!!...???###%%%")
    assert not is_noisy("this is a perfectly clean sentence")


def test_length_ratio_boundaries():
    # ratios exactly at the bounds are kept
    assert length_ratio_ok("a b c d", "x y", min_ratio=0.5, max_ratio=2.0)  # 2.0
    assert length_ratio_ok("a b", "x y z w", min_ratio=0.5, max_ratio=2.0)       # 0.5
    assert not length_ratio_ok("a b c d e", "x y", min_ratio=0.5, max_ratio=2.0)  # 2.5
    assert not length_ratio_ok("a b", "", min_ratio=0.5, max_ratio=2.0)          # empty pt


def test_pair_hash_deterministic_and_order_sensitive():
    h1 = pair_hash("hello world", "ola mundo")
    assert h1 == pair_hash("hello world", "ola mundo")
    assert h1 != pair_hash("ola mundo", "hello world")


def test_pair_hash_preserves_sentence_boundaries():
    assert pair_hash("this city|||Maria", "esta cidade") != pair_hash(
        "this city", "Maria|||esta cidade"
    )


class FakeLID:
    """Language predictor keyed by exact text; unknown text -> ('en', 0.99)."""

    def __init__(self, overrides):
        self.overrides = overrides

    def predict(self, texts):
        langs, scores = [], []
        for t in texts:
            lang, score = self.overrides.get(t, ("en", 0.99))
            langs.append(lang)
            scores.append(score)
        return langs, scores


def test_clean_parallel_corpus_filters():
    en = [
        "the cat sat on the mat",                        # keep
        "keep this clean pair",                          # keep
        "keep this clean pair",                          # duplicate -> drop
        "bonjour pas anglais du tout ici",               # wrong language -> drop
        "http://spam.com is here now",                   # noisy URL -> drop
        "low confidence sentence right here",            # LID score < 0.8 -> drop
        "short",                                         # below min_len -> drop
        "one two three four five six seven eight nine",  # length ratio -> drop
        "the café is open today",                       # non-ASCII English -> drop
    ]
    pt = [
        "o gato sentou no tapete",
        "mantenha este par limpo",
        "mantenha este par limpo",
        "bonjour pas anglais du tout ici",
        "http://spam.com esta aqui agora",
        "frase de baixa confianca aqui",
        "curto",
        "palavra um dois",
        "o cafe esta aberto hoje",
    ]
    lid = FakeLID({
        "o gato sentou no tapete": ("pt", 0.99),
        "mantenha este par limpo": ("pt", 0.99),
        "http://spam.com esta aqui agora": ("pt", 0.99),
        "frase de baixa confianca aqui": ("pt", 0.99),
        "curto": ("pt", 0.99),
        "palavra um dois": ("pt", 0.99),
        "o cafe esta aberto hoje": ("pt", 0.99),
        "bonjour pas anglais du tout ici": ("fr", 0.99),
        "low confidence sentence right here": ("en", 0.5),
    })

    clean_en, clean_pt = clean_parallel_corpus(
        en, pt, lid=lid,
        min_len=3, max_len=1024,
        lang_score_thresh=0.8,
        batch_size=2,  # force multiple flushes; dedup must span batches
    )

    assert clean_en == ["the cat sat on the mat", "keep this clean pair"]
    assert clean_pt == ["o gato sentou no tapete", "mantenha este par limpo"]


@pytest.mark.parametrize("force_collision", [False, True])
def test_dedup_preserves_distinct_pairs(monkeypatch, force_collision):
    if force_collision:
        monkeypatch.setattr("clean.pair_hash", lambda en, pt: 0)

    en = ["this city is huge|||Maria Silva", "this city is huge"]
    pt = ["esta cidade muito grande", "Maria Silva|||esta cidade muito grande"]
    lid = FakeLID({text: ("pt", 0.99) for text in pt})

    assert clean_parallel_corpus(en * 2, pt * 2, lid=lid, batch_size=1) == (en, pt)


@pytest.mark.parametrize("en_count,pt_count", [(1, 2), (2, 1)])
def test_cleaning_requires_aligned_corpus_sides(en_count, pt_count):
    en = iter(["a clean English sentence"] * en_count)
    pt = iter(["uma frase em portugues"] * pt_count)
    lid = FakeLID({"uma frase em portugues": ("pt", 0.99)})

    with pytest.raises(ValueError, match=r"zip\(\)"):
        clean_parallel_corpus(en, pt, lid=lid, batch_size=1)


@pytest.mark.parametrize("lang_count,score_count", [(1, 2), (2, 1), (3, 2), (2, 3)])
def test_cleaning_requires_one_prediction_per_text(monkeypatch, lang_count, score_count):
    lid = FakeLID({})
    monkeypatch.setattr(
        lid, "predict", lambda texts: (["en"] * lang_count, [0.99] * score_count)
    )
    en = ["a clean English sentence", "another clean English sentence"]
    pt = ["uma frase em portugues", "outra frase em portugues"]

    with pytest.raises(ValueError, match=r"zip\(\)"):
        clean_parallel_corpus(en, pt, lid=lid)


def test_clean_parallel_corpus_empty_input():
    lid = FakeLID({})
    clean_en, clean_pt = clean_parallel_corpus([], [], lid=lid)
    assert clean_en == []
    assert clean_pt == []


@pytest.mark.parametrize("score", [float("nan"), float("inf"), float("-inf")])
@pytest.mark.parametrize("lang", ["en", "pt"])
def test_cleaning_rejects_nonfinite_lid_scores(score, lang):
    en = ["a clean English sentence"]
    pt = ["uma frase em portugues"]
    overrides = {pt[0]: ("pt", 0.99)}
    overrides[en[0] if lang == "en" else pt[0]] = (lang, score)

    assert clean_parallel_corpus(en, pt, lid=FakeLID(overrides)) == ([], [])


def test_cleaning_accepts_lid_score_at_threshold():
    en = ["a clean English sentence"]
    pt = ["uma frase em portugues"]
    lid = FakeLID({en[0]: ("en", 0.8), pt[0]: ("pt", 0.8)})

    assert clean_parallel_corpus(en, pt, lid=lid, lang_score_thresh=0.8) == (en, pt)


@pytest.mark.parametrize(
    "threshold", ["lang_score_thresh", "min_ratio", "max_ratio", "max_punct_ratio"]
)
@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_nonfinite_filter_thresholds_rejected(threshold, value, capsys):
    message = f"{threshold} must be finite"
    with pytest.raises(ValueError, match=message):
        PrepConfig(**{threshold: value})

    with pytest.raises(SystemExit) as error:
        PrepConfig.from_cli([f"--{threshold}={value}"])
    assert error.value.code == 2
    assert message in capsys.readouterr().err

    with pytest.raises(ValueError, match=message):
        clean_parallel_corpus([], [], lid=FakeLID({}), **{threshold: value})


def test_noise_filter_rejects_nonfinite_threshold():
    with pytest.raises(ValueError, match="max_punct_ratio must be finite"):
        is_noisy("wow !!! ??? !!!", max_punct_ratio=float("nan"))


def test_length_filter_rejects_nonfinite_threshold():
    with pytest.raises(ValueError, match="min_ratio must be finite"):
        length_ratio_ok("a b c", "x y z", min_ratio=float("nan"))
