from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MAIN = (ROOT / "main.tex").read_text(encoding="utf-8")


def test_abstract_under_200_words():
    text = (ROOT / "ABSTRACT.txt").read_text(encoding="utf-8").strip()
    assert len(text.split()) <= 200


def test_four_highlights_in_word_range():
    lines = (ROOT / "HIGHLIGHTS.md").read_text(encoding="utf-8").splitlines()
    hs = [ln[2:].strip() for ln in lines if ln.startswith("- ")]
    assert len(hs) == 4
    assert all(18 <= len(h.split()) <= 22 for h in hs)


def test_required_sections_present():
    for sec in ["Research objectives", "Dataset and sample description",
                "Baseline comparison and positioning", "Theoretical and practical implications"]:
        assert f"\\section{{{sec}}}" in MAIN


def test_five_detector_families():
    for fam in ["D0 constant negative", "D1 stale", "D2 rule-first",
                "D3 refreshed", "D4 fusion"]:
        assert fam in MAIN


def test_macro_f1_identity_and_nested_cost():
    assert "F1^{(0)}-F1^{(1)}" in MAIN
    assert "nested selection" in MAIN


def test_twenty_seven_references():
    assert MAIN.count("\\bibitem{") == 27


def test_anonymized_manuscript():
    for bad in ["Xiaole Han", "hanxiaoleop", "0009-0009-9611-2368",
                "Qilu Institute", "github.com/hanxiaole666"]:
        assert bad not in MAIN


def test_pdf_compiles_cleanly():
    log = (ROOT / "main.log").read_text(encoding="utf-8", errors="ignore")
    assert ("Output written on main.pdf" in log
            or "Output written on main_v7.pdf" in log
            or "Output written on main_v8.pdf" in log
            or "Output written on main_v9.pdf" in log
            or "Output written on main_v10.pdf" in log
            or "Output written on main_v11.pdf" in log
            or "Output written on main_v12.pdf" in log
            or "Output written on main_v13.pdf" in log
            or "Output written on main_v14.pdf" in log
            or "Output written on main_v15.pdf" in log
            or "Output written on main_v16.pdf" in log
            or "Output written on main_v17.pdf" in log
            or "Output written on main_v18.pdf" in log
            or "Output written on main_v19.pdf" in log
            or "Output written on main_v20.pdf" in log
            or "Output written on main_v21.pdf" in log
            or "Output written on main_v22.pdf" in log
            or "Output written on main_v23.pdf" in log)
    assert "Warning" not in log
    assert "Overfull" not in log
