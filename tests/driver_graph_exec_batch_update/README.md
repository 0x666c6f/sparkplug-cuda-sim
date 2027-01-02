Driver executable batch memory setters validate the entire operation list
before copying it. The probe verifies permitted write address/value
updates, rejection of count/context/type/write-flag changes, and unchanged
executable outputs after those rejections. Its launches only run
write operations targeting an allocated 32-byte buffer.

Before each launch, the probe queues the buffer reset on the launch
stream. This orders the reset before the write-only graph on a
nonblocking stream. The installed replay includes the first launch,
before any executable setter has run.
