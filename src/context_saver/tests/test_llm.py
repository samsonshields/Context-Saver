from context_saver.llm import strip_thinking


def test_strip_thinking_removes_reasoning_block():
    assert strip_thinking("<think>\nhmm\n</think>\n\nAnswer") == "Answer"


def test_strip_thinking_leaves_plain_text_alone():
    assert strip_thinking("Just an answer") == "Just an answer"