from regime_lob.split import purged_temporal_split


def test_temporal_split_is_ordered_and_embargoed():
    split = purged_temporal_split(1_000, embargo=20)
    assert split.train.max() + 20 < split.validation.min()
    assert split.validation.max() + 20 < split.test.min()
    assert set(split.train).isdisjoint(split.validation)
    assert set(split.validation).isdisjoint(split.test)

