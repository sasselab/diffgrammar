"""
The explorer's network: a Streamlit component around vis-network (network/index.html) that draws the graph of
diffgrammar.view.data.network_graph and unfolds it on click. The browser holds the whole graph and does the
unfolding, dragging and zooming itself; only clicks come back to Python, as the component's value:

    {'nodes': [selected node ids], 'edges': [selected edge ids], 'last': {'type', 'id', 'kind', 'via'}, 'seq': n}

Node ids are 'c:<set>', 'm:<key>' and 'r:<coord>'; co-occurrence edge ids 'p:<set>|<a>|<b>'. `seq` counts the
clicks, so a rerun can tell a new click from the last one. The vis-network script is loaded from unpkg.com.
"""
from pathlib import Path
from typing import Optional, Sequence

import streamlit.components.v1 as components

_component = components.declare_component('diffgrammar_network', path=str(Path(__file__).parent / 'network'))


def network(graph: dict, version: str, height: int = 600, highlight: Sequence[str] = (), key: str = 'network') -> Optional[dict]:
    """Draw `graph`; the browser rebuilds it only when `version` changes. highlight: node ids drawn with a thick border."""
    return _component(graph=graph, version=version, height=int(height), highlight=list(highlight), key=key, default=None)
