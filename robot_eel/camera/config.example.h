
#ifndef CONFIG_H
#define CONFIG_H

// Camera defaults
#define CAMERA_FRAME_SIZE    FRAMESIZE_SVGA
#define CAMERA_JPEG_QUALITY  15
#define CAMERA_FB_COUNT      1

// Wi-Fi AP settings
// Replace these values in your local config.h
#define AP_SSID "YOUR_WIFI_NAME"
#define AP_PASS "YOUR_WIFI_PASSWORD"

// mDNS
#define HOSTNAME "robot"

// Servos
#define bodyNum 6

// UART Pins
#define UART_RX D10
#define UART_TX D9

#endif
