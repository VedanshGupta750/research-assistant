"""Regressions found by running 24 real arXiv papers (Parkinson's speech, medical image segmentation, fake-news
detection) through the pipeline. Every case below is a sentence or name taken from those papers."""
import pytest

from app.services import extraction as ex
from app.services.ingestion import _strip_nul


def _results(sentence):
    return [(round(float(m.group(1) or m.group(4)), 2), (m.group(2) or m.group(3)).lower())
            for m in ex.RESULT_RE.finditer(sentence) if ex.reportable_result(sentence, m)]


@pytest.mark.parametrize("sentence", [
    "4.5.1 Accuracy performance For the accuracy evaluation, we utilize the Dice coefficient [28].",
    "5.2.1 Accuracy Results The results of the proposed network are compared with other methods.",
    "Table 11 reports the F1-scores obtained by the two approaches across the three regimes.",
    "Table 5 shows the F1-scores obtained in the Dataset-Specific experiments by the 12 different approaches.",
    "Table 2 contains the AUC and accuracy score of the four machine learning models.",
    "F1-score = 2 × Precision × Recall Precision + Recall where Precision = TP TP + FP, Recall = TP TP + FN",
    "It achieved an AUROC of 85.89% and an accuracy of 81.01%, surpassing the closest competitor by 5% in AUROC.",
    "This increased accuracy of 0.06% demonstrated the Bayesian algorithm as an important component.",
    "DP model at ε = 7.51 showed a 4.23% reduction in accuracy and a slight fairness bias.",
    "it exhibits an average decrease of 5.4% on accuracy, 8.6% on macroprecision, and 7.6% on macro-F1.",
    "[170] reported 100% accuracy using SVM on a similarly limited dataset, raising concerns about generalizability.",
    "Celebrity .59 .62 .60 .60 .58 .59 .66 .70 .67 .68 .64 .65 .48 .76 .58 .42 .18 .25 Cidii 1.0 .93 .96 F1",
    "the BiGRU-optimized Transformer achieves 100% accuracy on the training set",
])
def test_non_results_are_rejected(sentence):
    kept = _results(sentence)
    assert all(v not in (5.1, 2.1, 11.0, 5.0, 2.0, 0.06, 4.23, 5.4, 8.6, 7.6, 100.0) for v, _ in kept), kept


@pytest.mark.parametrize("sentence,expected", [
    ("It achieved an AUROC of 85.89% and an accuracy of 81.01%, surpassing the closest competitor by 5% in AUROC.",
     {(85.89, "auroc"), (81.01, "accuracy")}),
    ("A significant performance drop occurred (e.g., 23.96% accuracy, 23.91 F1 score for PC-GITA to EWA-DB).",
     {(23.96, "accuracy")}),
    ("Our model reaches 91.3% accuracy on PC-GITA, outperforming the method of [12].", {(91.3, "accuracy")}),
    ("and 99.67% accuracy on the test set", {(99.67, "accuracy")}),
])
def test_real_results_are_kept(sentence, expected):
    assert expected <= set(_results(sentence))


@pytest.mark.parametrize("raw,clean", [
    ("The PC-GITA", "PC-GITA"), ("PHEME dataset", "PHEME"), ("For GossipCop", "GossipCop"),
    ("CVC- ClinicDB", "CVC-ClinicDB"), ("LibriSpeech46", "LibriSpeech"), ("The ISIC-2018", "ISIC-2018"),
    ("DRIVE dataset", "DRIVE"), ("CIFAR-10", "CIFAR-10"), ("MIMIC-III", "MIMIC-III"),
    ("PC-GITA44", "PC-GITA"), ("ISBI 2012 cell segmentation challenge", "ISBI 2012 cell segmentation challenge"),
    ("Open Images", "Open Images"), ("mPower", "mPower"),
])
def test_dataset_names_are_normalised(raw, clean):
    assert ex.clean_dataset_name(raw) == clean


@pytest.mark.parametrize("raw", ["five real-world datasets", "Four heterogeneous sustained-vowel datasets",
                                 "Single", "Additional", "DP The German", "CLP Control Overall Full",
                                 "Ahmed et al., 2018", "MRI", "CT-scan", "Mammogram", "Official", "External",
                                 "Open Access", "cell nuclei", "speech disorders"])
def test_dataset_descriptions_are_rejected(raw):
    assert ex.clean_dataset_name(raw) is None


@pytest.mark.parametrize("raw,clean", [
    ("fusion model", None), ("Gender adversary", None), ("Gradient-inversion attack", None),
    ("Dense atrous convolution (DAC) block", None), ("heterogeneous content encoder", None),
    ("Transformer model", "Transformer"), ("CE-Net", "CE-Net"), ("Random Walk with Restart (RWR)", "Random Walk with Restart"),
    ("Support-vector-machine", "SVM"), ("CNN, ANN", None), ("ImageNet", None),
])
def test_method_names_are_cleaned(raw, clean):
    assert ex.clean_method_name(raw) == clean


def test_name_key_merges_spelling_variants():
    assert ex.name_key("U-Net") == ex.name_key("U-NET") == ex.name_key("U-net")
    assert ex.name_key("UNet++") != ex.name_key("U-Net")


@pytest.mark.parametrize("title,label", [
    ("Localization of Fake News Detection via Multitask Transfer Learning", "Fake News Detection"),
    ("Transformer based Automatic COVID-19 Fake News Detection System", "COVID-19 Fake News Detection"),
    ("MIScnn: A Framework for Medical Image Segmentation with Convolutional Neural Networks", "Medical Image Segmentation"),
    ("Medical Image Segmentation Using a U-Net type of Architecture", "Medical Image Segmentation"),
])
def test_fallback_problem_label_names_the_task(title, label):
    assert ex.readable_problem_label(title) == label


def test_possessive_without_apostrophe_is_recognised():
    assert "Parkinson's disease detection" in ex.find_entities(
        "A Methodological Review of Parkinsons Disease Detection Across Modalities", "problems") or \
        ex.find_entities("Parkinsons disease detection", "problems")


@pytest.mark.parametrize("sentence,expected", [
    ("CE-Net achieves a Dice coefficient of 0.9 on the lung segmentation task.", (90.0, "Dice")),
    ("Our model obtains 85.3% mIoU on ISIC-2018.", (85.3, "IoU")),
])
def test_segmentation_metrics_are_extracted(sentence, expected):
    got = {(round(float(m.group(1) or m.group(4)) * (100 if float(m.group(1) or m.group(4)) <= 1 and "%" not in m.group(0) else 1), 2),
            ex._norm_metric(m.group(2) or m.group(3)))
           for m in ex.RESULT_RE.finditer(sentence) if ex.reportable_result(sentence, m)}
    assert expected in got


def test_problem_merge_never_crosses_accounts():
    from app.db import Paper, PaperProblem, Problem, SessionLocal, User
    from app.security import hash_password
    with SessionLocal() as db:
        a = User(name="a", email="merge-a@example.com", password_hash=hash_password("password123"))
        b = User(name="b", email="merge-b@example.com", password_hash=hash_password("password123"))
        db.add_all([a, b]); db.flush()
        other = Paper(title="x", upload_user_id=a.id, status="ready")
        mine = Paper(title="y", upload_user_id=b.id, status="ready")
        db.add_all([other, mine]); db.flush()
        leaked = Problem(name="PD speech classification task"); db.add(leaked); db.flush()
        db.add(PaperProblem(paper_id=other.id, problem_id=leaked.id)); db.flush()
        got = ex.resolve_problem(db, "PD speech classification", mine)
        assert got.id != leaked.id and got.name == "PD speech classification"
        db.rollback()


def test_llm_entity_with_unlisted_category_is_kept():
    class C:
        id, text = 1, "In summary, UNet++ differs from the original U-Net in three ways."
    items = [{"name": "UNet++", "role": "proposed", "category": "segmentation",
              "quote": "In summary, UNet++ differs from the original U-Net in three ways."},
             {"name": "MFCC", "role": "used", "category": "feature", "quote": "In summary, UNet++ differs from the original U-Net in three ways."}]
    got = ex.grounded_llm_entities(items, "methods", [C()])
    assert [g["name"] for g in got] == ["UNet++"] and got[0]["category"] == "model"


def test_invalid_json_reply_is_retried(monkeypatch):
    from app.services import llm as llm_mod
    replies = iter(['{"a": "the "quick" fox"}', '{"a": "the \\"quick\\" fox"}'])
    monkeypatch.setattr(llm_mod.LLMClient, "complete", lambda self, *a, **k: next(replies))
    assert llm_mod.llm.complete_json("s", "u") == {"a": 'the "quick" fox'}


def test_nul_bytes_are_stripped_from_parsed_pdf():
    data = {"meta": {"title": "UNet++\x00"}, "chunks": [{"text": "a\x00b", "page": 1}]}
    assert _strip_nul(data) == {"meta": {"title": "UNet++"}, "chunks": [{"text": "ab", "page": 1}]}
