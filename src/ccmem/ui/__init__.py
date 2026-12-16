"""The `mem` views: one module per question (is it running, what is in memory, how it is
used, background work, cost, speed, redaction, sessions), each a data layer that returns
plain dataclasses (also the --json output) and a renderer that draws them with rich.
`explore` is the textual app for browsing sessions and trying the search."""
