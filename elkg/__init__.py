"""Event Log Knowledge Graph Construction: tabular event logs to RDF.

Three modules in a row: :mod:`elkg.preprocessing` loads and cleans the log,
:mod:`elkg.mapping` generates a YARRRML mapping and runs it with RMLMapper,
and :mod:`elkg.export` writes the graph to disk. A Streamlit GUI and a CLI
drive the same three. Start reading at :mod:`elkg.mapping.yarrrml`, which is
where the mapping document is produced.
"""

__version__ = "1.0.0"
