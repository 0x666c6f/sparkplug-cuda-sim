Replay Driver graph event record and wait getters on cloned nodes
whose source graph has been destroyed. The fixture checks the original
event identity, current context and output preservation on wrong node
kind and null arguments. All events stay live throughout the probe.
