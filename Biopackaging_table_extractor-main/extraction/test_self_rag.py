from self_rag import (
    clamp_chunk_params,
    parse_chunking_critic_result,
    should_reindex,
    bump_overlap_for_weak,
)


def test_clamp_chunk_params_bounds():
    assert clamp_chunk_params(100, 10) == (1000, 200)
    assert clamp_chunk_params(5000, 900) == (2000, 800)
    size, ov = clamp_chunk_params(1200, 700)
    assert size == 1200
    assert ov < size / 2
    assert ov <= 800


def test_parse_chunking_critic_result_normalizes():
    raw = {
        "chunking_score": "0.4",
        "issues": ["too_large"],
        "suggested_chunk_size": 1200,
        "suggested_overlap": 450,
        "reindex": True,
    }
    out = parse_chunking_critic_result(raw)
    assert out["chunking_score"] == 0.4
    assert out["suggested_chunk_size"] == 1200
    assert out["suggested_overlap"] == 450
    assert out["reindex"] is True
    assert out["issues"] == ["too_large"]


def test_should_reindex_threshold():
    assert should_reindex({"chunking_score": 0.5, "reindex": True}) is True
    assert should_reindex({"chunking_score": 0.7, "reindex": True}) is False
    assert should_reindex({"chunking_score": 0.2, "reindex": False}) is False


def test_should_reindex_on_weak_overlap():
    # High score + reindex=False, but weak_overlap must force re-chunking
    assert should_reindex({
        "chunking_score": 0.72,
        "reindex": False,
        "issues": ["weak_overlap"],
    }) is True
    assert should_reindex({
        "chunking_score": 0.9,
        "reindex": False,
        "issues": ["too_large"],
    }) is False


def test_bump_overlap_for_weak():
    size, ov = bump_overlap_for_weak(1200, 400)
    assert size == 1200
    assert ov > 400
    assert ov < size / 2

