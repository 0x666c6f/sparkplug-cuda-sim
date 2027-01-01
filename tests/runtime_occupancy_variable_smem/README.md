# Installed variable shared-memory occupancy callback

`runtime_occupancy_variable_smem_installed` runs the opt-in Runtime callback template from the relocated emulator package. With block limit 300 and a callback requesting 100 bytes per thread, it expects block size 192, minimum grid size 240, and status 0. Changing the callback to 10 bytes per thread returns 256 and 288 with status 0, and the control must fail the nominal occupancy comparison without relying on the input label.

Both no-flags rows are copied from `tests/device_names/gb10.txt`. The independently retained gate 2300 trace gave the same tuples at flags 0 and 1. Gate 2330's installed refusal and available-memory coverage remains in `tests/occupancy_queries_installed`.
