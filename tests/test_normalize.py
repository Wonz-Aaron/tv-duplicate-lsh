"""Step 3: title normalization tests.

Part 1 (always runs): real titles with exact expected outputs, rule by rule.
Part 2 (needs the dataset): properties that must hold for all 1,624 titles.
"""

import ast
import re
from pathlib import Path

import pytest

from src import config
from src.normalize import normalize_title, normalize_titles

# ---------------------------------------------------------------------------
# Part 1: real titles -> exact expected output
# ---------------------------------------------------------------------------
CASES = [
    # Newegg prefix, "Refurbished:", "(45.9" Diag.)" removed
    ('Newegg.com - Refurbished: Samsung 46" Class (45.9" Diag.) 1080p 240Hz LED HDTV UN46ES6580',
     "samsung 46inch class 1080p 240hz led hdtv un46es6580"),
    # Amazon "46-Inch"; colour kept
    ("Samsung UN46ES6580 46-Inch 1080p 120Hz 3D Slim LED HDTV (Black)",
     "samsung un46es6580 46inch 1080p 120hz 3d slim led hdtv black"),
    # Best Buy suffix, diag fragment, hyphen in model number
    ('Sharp AQUOS 80" Class 80" Diag. LED 1080p 120Hz Smart HDTV LC-80LE650U - Best Buy',
     "sharp aquos 80inch class led 1080p 120hz smart hdtv lc80le650u"),
    ("Newegg.com - Sharp LC80LE650U", "sharp lc80le650u"),
    # broken trademark sign, Best Buy " / " layout
    ('Insignia\x99 - 46" Class / LCD / 1080p / 120Hz / HDTV',
     "insignia 46inch class lcd 1080p 120hz hdtv"),
    # TheNerds tail, "120 Hz", "LED-LCD"
    ('Vizio E470I-A0 47" 1080p LED-LCD TV - 16:9 - HDTV 1080p - 120 Hz - E470IA0 - LCD TVs - VIZIO, INC. LCD TVs - TheNerds.net',
     "vizio e470ia0 47inch 1080p ledlcd tv 16 9 hdtv 1080p 120hz e470ia0"),
    # glued Best Buy fraction '2812" Diag.' (= 28 1/2) removed
    ('Philips 4000 Series 29" Class 2812" Diag. LED 720p 60Hz HDTV 29PFL4508F7 - Best Buy',
     "philips 4000 series 29inch class led 720p 60hz hdtv 29pfl4508f7"),
    # curly inch mark, en-dash, Blu-Ray
    ("Newegg.com - Toshiba 65” 4K Ultra HD 240Hz Smart LED TV with 3D Blu-Ray Player and Soundbar – 65L9300UBDX6400K",
     "toshiba 65inch 4k ultra hd 240hz smart led tv with 3d bluray player and soundbar 65l9300ubdx6400k"),
    # "(31.5" Measured Diagonally)"
    ('Newegg.com - LG Class 32" (31.5" Measured Diagonally) 720p 60Hz LED-LCD HDTV 32LS3400',
     "lg class 32inch 720p 60hz ledlcd hdtv 32ls3400"),
    # "(64.5-Inch diag)", "240 Hz", hyphenated series
    ("Sony KDL65HX729 240 Hz 65-Inch Class (64.5-Inch diag) LED HX729-Series Internet TV",
     "sony kdl65hx729 240hz 65inch class led hx729series internet tv"),
    # "65 Class" without inch mark; diag without inch mark
    ("Newegg.com - Samsung 65 Class (64.5 Diagonal size) 1080p 240Hz LED-LCD HDTV UN65F7100",
     "samsung 65inch class 1080p 240hz ledlcd hdtv un65f7100"),
    # Amazon model-year tags in both bracket styles
    ("Samsung UN46D6400 46-Inch 1080p 120 Hz 3D LED HDTV (Black) [2011 MODEL] (2011 Model)",
     "samsung un46d6400 46inch 1080p 120hz 3d led hdtv black"),
    # slash inside a model number is joined ...
    ('Newegg.com - Philips 7000 40" 1080p 120Hz LED-LCD HDTV 40PFL7705DV/F7',
     "philips 7000 40inch 1080p 120hz ledlcd hdtv 40pfl7705dvf7"),
    # ... but a slash between words separates them
    ('Newegg.com - Haier  19" 720p LED/DVD TV', "haier 19inch 720p led dvd tv"),
    # single-quote inch mark inside a diag fragment
    ("Newegg.com - Samsung 6300 46\" Class (45.9' Diagonal size) 1080p 120Hz LED-LCD HDTV",
     "samsung 6300 46inch class 1080p 120hz ledlcd hdtv"),
    # bare size in parentheses '(49.6")'
    ('Newegg.com - Philips 5000 series 50 Class (49.6") 1080p 240Hz LED-LCD HDTV',
     "philips 5000 series 50inch class 1080p 240hz ledlcd hdtv"),
    # "Open Box:", "Roku(R)"; a bare "39" is NOT guessed to be a size
    ("Newegg.com - Open Box: Westinghouse 2800 39 1080P 60 Hz Direct Led Roku(R) Ready Hdtv",
     "westinghouse 2800 39 1080p 60hz direct led roku ready hdtv"),
    ('Newegg.com - 32" LED 60Hz 720p Refurb', "32inch led 60hz 720p"),
    ('NEC Refurbished 46" Class 46" Diag. LEDLCD TV 1080p HDTV',
     "nec 46inch class ledlcd tv 1080p hdtv"),
]


@pytest.mark.parametrize("raw, expected", CASES)
def test_real_titles(raw, expected):
    assert normalize_title(raw) == expected


@pytest.mark.parametrize("raw, _", CASES)
def test_idempotent_on_fixtures(raw, _):
    once = normalize_title(raw)
    assert normalize_title(once) == once


def test_hyphen_variants_of_a_model_number_coincide():
    assert normalize_title("LC-80LE650U") == normalize_title("LC80LE650U") == "lc80le650u"
    assert normalize_title("E470I-A0") == normalize_title("E470IA0") == "e470ia0"


def test_unit_variants_coincide():
    sizes = ['46"', "46''", "46-Inch", "46 inch", "46 Inches", "46”", "46 In."]
    assert {normalize_title(s) for s in sizes} == {"46inch"}
    assert {normalize_title(s) for s in ["120Hz", "120 Hz", "120HZ", "120-Hz", "120  hz"]} == {"120hz"}
    assert normalize_title("LED-LCD") == normalize_title("LEDLCD") == "ledlcd"


def test_discriminative_tokens_survive():
    out = normalize_title('Samsung 55" Class 1080p 240Hz 3D LED HDTV UN55ES8000').split()
    for token in ["samsung", "55inch", "1080p", "240hz", "3d", "led", "un55es8000"]:
        assert token in out
    # different models stay different
    assert normalize_title("QN90B") != normalize_title("QN90BN")
    assert normalize_title("UN46ES6580") != normalize_title("UN46ES6500")


def test_output_alphabet_and_spacing():
    out = normalize_title("  Weird!!  (Title) — with; punctuation & 31.5 decimals. ")
    assert re.fullmatch(r"[a-z0-9.]+( [a-z0-9.]+)*", out)
    assert "31.5" in out and not out.endswith(".")


def test_normalize_titles_keeps_order():
    raws = [c[0] for c in CASES[:3]]
    assert normalize_titles(raws) == tuple(normalize_title(r) for r in raws)


def test_normalize_module_does_not_touch_gold_fields():
    # Leakage guard: no identifier or import in the pipeline code (everything
    # except the _main review helper) may refer to gold labels, url or the loader.
    tree = ast.parse((Path(__file__).parent.parent / "src" / "normalize.py").read_text(encoding="utf-8"))
    pipeline = [n for n in tree.body
                if not (isinstance(n, ast.FunctionDef) and n.name == "_main") and not isinstance(n, ast.If)]
    identifiers = set()
    for node in pipeline:
        for sub in ast.walk(node):
            if isinstance(sub, ast.Name):
                identifiers.add(sub.id)
            elif isinstance(sub, ast.Attribute):
                identifiers.add(sub.attr)
            elif isinstance(sub, ast.arg):
                identifiers.add(sub.arg)
            elif isinstance(sub, ast.ImportFrom):
                identifiers.add(sub.module or "")
            elif isinstance(sub, ast.alias):
                identifiers.add(sub.name)
    lowered = {i.lower() for i in identifiers}
    for forbidden in ("modelid", "gold", "url", "true_pairs", "data_loader"):
        assert not any(forbidden in i for i in lowered), forbidden


# ---------------------------------------------------------------------------
# Part 2: properties over the whole dataset
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def titles():
    if not (config.DATA_ZIP.exists() or config.DATA_JSON.exists()):
        pytest.skip(f"dataset not found; download {config.DATA_URL} into {config.DATA_DIR}")
    from src.data_loader import load_dataset

    records, gold = load_dataset()
    return [r.title for r in records], [normalize_title(r.title) for r in records], gold


def test_all_titles_idempotent_and_nonempty(titles):
    _, normalized, _ = titles
    for out in normalized:
        assert out
        assert normalize_title(out) == out


def test_no_boilerplate_or_diag_left(titles):
    _, normalized, _ = titles
    forbidden = ["newegg", "best buy", "thenerds", "diag", "refurb", "open box",
                 "measured", "actual size", "viewable", "2011 model", "2012 model"]
    leftovers = [(w, out) for out in normalized for w in forbidden if w in out]
    assert leftovers == []


def test_clean_alphabet_units_and_no_glued_fractions(titles):
    _, normalized, _ = titles
    for out in normalized:
        assert re.fullmatch(r"[a-z0-9.]+( [a-z0-9.]+)*", out), out
        assert not re.search(r"\d\s+hz\b", out), out           # Hz always attached
        assert not re.search(r"\b\d{3,}(\.\d+)?inch", out), out  # no 2812inch etc.


def test_resolutions_and_refresh_rates_preserved(titles):
    raw, normalized, _ = titles
    for r, out in zip(raw, normalized):
        raw_res = {m.lower() for m in re.findall(r"\b\d{3,4}[pPiI]\b", r)}
        raw_hz = {m for m in re.findall(r"(\d+)\s*-?\s*[hH][zZ]\b", r)}
        assert raw_res <= set(out.split()), (r, out)
        assert {f"{h}hz" for h in raw_hz} <= set(out.split()), (r, out)


def test_model_numbers_in_titles_preserved(titles):
    # Test-only use of gold labels: whenever the raw title contains the model
    # number as a token (ignoring case/hyphens/slashes), it must survive.
    raw, normalized, gold = titles
    squash = lambda s: re.sub(r"[^a-z0-9]", "", s.lower())  # noqa: E731
    checked = 0
    for r, out, model_id in zip(raw, normalized, gold):
        m = squash(model_id)
        if any(squash(tok) == m for tok in r.split()):
            checked += 1
            assert m in out.split(), (model_id, r, out)
    assert checked == 1318
