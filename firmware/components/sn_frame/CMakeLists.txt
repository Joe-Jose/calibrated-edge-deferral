# Pure logic (all builds): SNR1 raw-stream framing + CRC-32. Host-compilable C (sentinel/tests/test_frame_host_c.py).
idf_component_register(SRCS "sn_frame.c" "sn_frame_selftest.c" INCLUDE_DIRS "include")
