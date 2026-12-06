# Hardware only (CONFIG_SENTINEL_HW): recording-mode streamer. Header-only in the QEMU build.
set(srcs "")
if(CONFIG_SENTINEL_HW)
    set(srcs "sn_rig.c")
endif()
idf_component_register(SRCS ${srcs} INCLUDE_DIRS "include"
    PRIV_REQUIRES sn_frame drv_adxl345 drv_acs712 drv_inmp441 esp_driver_usb_serial_jtag esp_timer nvs_flash esp_system heap log)
