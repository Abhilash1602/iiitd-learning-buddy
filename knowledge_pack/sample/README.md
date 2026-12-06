# Synthetic sample data

These files have the same columns as the private knowledge-pack files but contain
**invented** companies, projects, grade distributions and placement rates. They exist so
a public clone runs end to end. The real files are built by the maintainer into
`knowledge_pack/private/` (gitignored) and are never committed.

Regenerate with `python -m scripts.make_sample_pack`.
