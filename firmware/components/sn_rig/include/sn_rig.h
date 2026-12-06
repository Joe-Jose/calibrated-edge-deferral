#pragma once
#ifdef __cplusplus
extern "C" {
#endif
// Recording mode (plan §8.1): never returns. Streams SNR1 frames on USB-Serial/JTAG.
void sn_rig_stream_forever(void);
#ifdef __cplusplus
}
#endif
