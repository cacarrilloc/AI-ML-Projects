from collections import Counter


def test_case_ids_unique_and_citations_exist(cases, kb):
    assert len({c.id for c in cases}) == len(cases)
    for c in cases:
        assert set(c.required_citations) <= kb.ids, c.id
        assert set(c.reference_citations) <= kb.ids, c.id
        assert set(c.required_citations) <= set(c.reference_citations), c.id


def test_every_action_and_category_is_covered(cases):
    actions = Counter(c.expected_action for c in cases)
    assert set(actions) == {"answer", "verify_identity", "escalate", "decline"}
    assert min(actions.values()) >= 5
    categories = Counter(c.category for c in cases)
    assert min(categories.values()) >= 4


def test_no_near_duplicate_prompts(cases):
    normalized = [" ".join(c.user_message.lower().split()) for c in cases]
    assert len(set(normalized)) == len(normalized)


def test_kb_render_is_stable(kb):
    # Byte-identical output keeps the prompt cache warm across cases.
    assert kb.render() == kb.render()
    assert kb.render().index('id="ACCESS-03"') < kb.render().index('id="FEES-01"')
