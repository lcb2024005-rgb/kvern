from kvern.generation.stopping import finish_reason


def test_continues_while_under_the_limit():
    assert finish_reason(5, generated=1, max_new_tokens=3, eos_token_ids={9}) is None


def test_stops_on_any_end_token():
    assert finish_reason(9, generated=1, max_new_tokens=3, eos_token_ids={8, 9}) == "stop"


def test_stops_at_the_token_limit():
    assert finish_reason(5, generated=3, max_new_tokens=3, eos_token_ids={9}) == "length"


def test_end_token_wins_when_it_arrives_at_the_limit():
    assert finish_reason(9, generated=3, max_new_tokens=3, eos_token_ids={9}) == "stop"
