idf_component_register(
    SRCS "main.cc" "dsp_cpw.cc" "edge_infer.cc" "hil_protocol.cc" "../src/edge_model_data.cc"
    INCLUDE_DIRS "." "../include"
    PRIV_REQUIRES espressif__esp-tflite-micro espressif__esp-dsp esp_driver_uart esp_driver_usb_serial_jtag esp_timer heap log
)
