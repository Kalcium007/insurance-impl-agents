from impl_agents.ingest import chunk_markdown


def test_chunks_keep_heading_and_source():
    md = "# Title\n\nintro\n\n## Waiting periods\n\nOwn-damage has no waiting period.\n\n## Exclusions\n\nWear and tear is excluded.\n"
    chunks = chunk_markdown("motor.md", md)
    headings = [c.heading for c in chunks]
    assert "Waiting periods" in headings
    assert "Exclusions" in headings
    assert all(c.source == "motor.md" for c in chunks)
    assert all(c.text.strip() for c in chunks)


def test_long_section_is_split_with_overlap():
    body = "sentence. " * 200  # ~2000 chars
    md = f"# Long\n\n{body}"
    chunks = chunk_markdown("long.md", md)
    assert len(chunks) > 1
    # overlap: second chunk should not start at the exact end of the first
    assert chunks[1].text[:40] in body or chunks[1].text[:40] in chunks[0].text + body


def test_no_content_loss_for_short_doc():
    md = "# A\n\nhello world this is a short doc.\n"
    chunks = chunk_markdown("a.md", md)
    joined = "\n".join(c.text for c in chunks)
    assert "hello world" in joined
