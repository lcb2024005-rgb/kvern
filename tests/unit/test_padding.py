from kvern.generation.padding import pad_left, position_ids


def test_shorter_prompts_are_padded_on_the_left():
    tokens, mask = pad_left([[7, 8, 9], [5]])
    assert tokens.tolist() == [[7, 8, 9], [0, 0, 5]]
    assert mask.tolist() == [[1, 1, 1], [0, 0, 1]]


def test_equal_lengths_need_no_mask():
    tokens, mask = pad_left([[1, 2], [3, 4]])
    assert tokens.tolist() == [[1, 2], [3, 4]]
    assert mask is None


def test_positions_count_real_tokens_only():
    _, mask = pad_left([[7, 8, 9], [5]])
    assert position_ids(mask).tolist() == [[0, 1, 2], [0, 0, 0]]
