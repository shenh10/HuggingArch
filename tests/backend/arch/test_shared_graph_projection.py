"""Shared component graphs survive consumption by multiple specs."""
from __future__ import annotations

from backend.arch.loader import SpecLoader


def test_specs_project_ports_without_writing_the_library_component():
    loader = SpecLoader()
    first = loader.get("llama")
    second = loader.get("qwen2")
    library = loader.component("pre_norm")
    library_nodes = tuple(library.graph.values())

    first_component = first.components["pre_norm"]
    second_component = second.components["pre_norm"]

    assert first_component is not library
    assert second_component is not library
    assert first_component is not second_component
    assert tuple(library.graph.values()) == library_nodes
    assert all(node.resolved_inputs == () for node in library.graph.values())
    assert any(node.resolved_inputs for node in first_component.graph.values())
    assert any(node.resolved_inputs
               for node in second_component.graph.values())
    assert all(
        first_component.graph[name] is not library.graph[name]
        and second_component.graph[name] is not library.graph[name]
        for name in library.graph)
