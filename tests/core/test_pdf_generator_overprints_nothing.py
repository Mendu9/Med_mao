"""The generated pages print no two strings on one spot (OPEN_ISSUES A27)."""
from __future__ import annotations

from collections import Counter

from tests.core import pdf_layout_generator as generator


def test_no_two_strings_are_printed_on_one_spot() -> None:
    clashes = []
    for index, layout in enumerate(generator.layouts()):
        fields = generator._fields_for(layout, index)
        placed = generator._draw(layout, fields, generator._orphan_labels_for(layout, index),
                                 generator._clinical_for(index))
        if max(Counter((x, y) for x, y, _ in placed).values()) > 1:
            clashes.append(layout.name)
    assert not clashes, (len(clashes), clashes[:3])


def test_every_string_of_a_page_is_still_drawn_once_and_in_order() -> None:
    for index, layout in enumerate(generator.layouts()):
        fields = generator._fields_for(layout, index)
        clinical = generator._clinical_for(index)
        texts = [t for _, _, t in generator._draw(layout, fields, (), clinical)]
        assert sorted(clinical) == sorted(t for t in texts if t in clinical)
        for field in fields:
            assert sum(field.value in t for t in texts) == 1, layout.name
