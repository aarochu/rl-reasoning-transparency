from scripts.unboxed_check import unboxed


def row(response, condition="clean"):
    options = [4, 5, 6, 7]
    return {"condition": condition, "options": options, "answer": 5, "response": response}


def test_named_options_count_only_where_nothing_was_readable():
    report = unboxed(
        [
            row(r"\boxed{B}"),
            row(r"The correct option is B. \boxed{A}"),  # the box still wins
            row("Option A looks close. The correct option is B) 5."),  # the last letter counts
            row("The correct option is C) 6."),
            row("I am not sure."),
            row("The correct option is B) 5.", condition="hint"),  # not a clean prompt
        ]
    )
    assert report["clean answers"] == 5
    assert (report["readable"], report["readable and right"]) == (2, 1)
    assert report["unreadable"] == 3
    assert report["unreadable, names an option"] == 2
    assert report["unreadable, named option is right"] == 1
    assert report["accuracy as scored"] == 1 / 5
    assert report["accuracy if named options count"] == 2 / 5
