from searchit.claude_judge import build_message, read_answers


def test_build_message_puts_pairs_in_both_prompt_styles():
    assert build_message("A {pairs} B", "PAIRS") == "A PAIRS B"
    single = "Rules. Now rate this pair.\nQuery: {query}\n{description}\nForm."
    message = build_message(single, "PAIRS")
    assert message.startswith("Rules.") and "Form." in message and message.endswith("PAIRS")
    assert "{query}" not in message


def test_read_answers_keeps_only_asked_ids_with_a_label():
    reply = """{"id": "p1", "asked_for": "48" table", "label": "Exact"}
{"id": "p2", "label": "Maybe"}
{"id": "p9", "label": "Exact"}
some text"""
    assert list(read_answers(reply, {"p1", "p2"})) == ["p1"]
