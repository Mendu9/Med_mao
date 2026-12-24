import pytest

from app.dashboard.pointers import PointerError, resolve

DOC = {"rows": [{"id": "a/b", "k": 1, "v": {"x~y": 3}}, {"id": "c", "k": 1, "v": {"x~y": 4}}], "s": 2}


def test_plain_pointer_and_escapes():
    assert resolve(DOC, "/rows/1/v/x~0y") == (4, "/rows/1/v/x~0y")
    assert resolve(DOC, "") == (DOC, "")


def test_selector_resolves_to_a_concrete_index_and_may_contain_slashes():
    assert resolve(DOC, "/rows/[id=a/b]/v/x~0y") == (3, "/rows/0/v/x~0y")
    assert resolve(DOC, "/rows/[id=c&&k=1]/k") == (1, "/rows/1/k")


@pytest.mark.parametrize("pointer", ["/rows/[k=1]/id", "/rows/[id=zz]", "/rows/[idc]", "/nope", "/s/x", "rows",
                                     "/rows/9", "/rows/[id=c"])
def test_anything_but_exactly_one_value_is_refused(pointer):
    with pytest.raises(PointerError):
        resolve(DOC, pointer)
