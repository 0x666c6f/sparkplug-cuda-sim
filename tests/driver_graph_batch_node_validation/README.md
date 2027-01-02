Ordinary Driver batch-memory graph node creation and parameter
replacement reject malformed operation lists before changing the graph
or overwriting an existing node. A zero-count list with a valid context
remains accepted. The probe checks the returned data and graph size
without instantiating or launching a graph.
