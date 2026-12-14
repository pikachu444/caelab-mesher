"""Resource preflight for materializing native cells and an editable document.

The portable candidate uses compact NumPy arrays. Native adoption additionally
owns Python objects, ID maps, rounded coordinates, native text, parsed line
indices and a private validated document state. Check the current machine's
headroom before that expansion; there is no element-count or file-size ceiling.
"""
from __future__ import annotations

from .storage import require_memory


def adoption_memory_estimate(node_count, cell_count, connectivity_count, *,
                             native_text_bytes, native_line_count,
                             existing_deck_bytes=0, native_materialized=False):
    """Conservative additional working memory, including the isolated audit.

    Byte allowances cover 64-bit CPython objects (including separate integer
    references), temporary sort/index tables, and simultaneous document/text
    copies. They intentionally exceed measured MeshNode/MeshCell allocations.
    This is a preflight estimate, not a promise that concurrent processes cannot
    consume the same headroom after the check.
    """
    values = (node_count, cell_count, connectivity_count, native_text_bytes,
              native_line_count, existing_deck_bytes)
    if any(type(value) is not int or value < 0 for value in values):
        raise ValueError("Mesh allocation counts must be nonnegative integers.")
    graph = 0 if native_materialized else 384 * node_count + 448 * cell_count + 40 * connectivity_count
    mappings = 256 * (node_count + cell_count) + 192 * node_count
    document = 12 * native_text_bytes + 256 * native_line_count + 8 * existing_deck_bytes
    # The native worker is bounded separately. Include its plausible live
    # arrays and topology buffers in the host/cgroup headroom, without imposing
    # the entire 3 GiB worker ceiling on a small candidate.
    inspection = min(3072 * 1024**2, 96 * 1024**2 + 256 * node_count
                     + 160 * cell_count + 48 * connectivity_count)
    return {"native_graph_bytes": graph, "mapping_bytes": mappings,
            "document_bytes": document, "inspection_bytes": inspection,
            "additional_bytes": graph + mappings + document + inspection}


def preflight_adoption(node_count, family_counts, *, existing_deck_bytes=0,
                       native_materialized=False):
    """Check widths/counts without materializing a second cell collection.

    ``family_counts`` contains (physical node width, element count, marker lines)
    tuples. A solid Wedge6/Pyramid5 has one marker and eight native corner slots.
    """
    cells = connectivity = lines = 0
    text = node_count * 72  # ten-column ID, three twenty-column coordinates, CRLF
    for width, count, markers in family_counts:
        if (type(width) is not int or width <= 0 or type(count) is not int or count < 0
                or type(markers) is not int or markers < 0):
            raise ValueError("Invalid native mesh inventory.")
        cells += count
        connectivity += width * count
        lines += (1 + markers) * count
        native_width = 8 if markers else width
        text += count * (10 * (native_width + 1) + 2 + 64 * markers)
    estimate = adoption_memory_estimate(node_count, cells, connectivity,
        native_text_bytes=text, native_line_count=node_count + lines,
        existing_deck_bytes=existing_deck_bytes, native_materialized=native_materialized)
    result = require_memory(estimate["additional_bytes"], label="Native mesh and editable document preparation")
    return {**estimate, **result}
