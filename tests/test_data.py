from src.esg_analyzer.data import LABELS, SAMPLE_DATA, id2label, label2id


def test_sample_data_labels_are_valid():
    valid_labels = set(LABELS)
    for row in SAMPLE_DATA:
        assert row["label"] in valid_labels
        assert row["text"]


def test_label_mappings_are_inverse():
    l2i = label2id()
    i2l = id2label()
    for label, idx in l2i.items():
        assert i2l[idx] == label


def test_sample_data_covers_every_label():
    seen = {row["label"] for row in SAMPLE_DATA}
    assert seen == set(LABELS)
