/**
 * @file ssd1306.h
 * @brief SSD1306 72x40 I2C OLED Driver for ESP32-C3 (ESP-IDF v5.1+)
 *
 * Hardware Mapping for 0.42" OLED on ESP32-C3:
 * - SDA: GPIO 5
 * - SCL: GPIO 6
 * - I2C Address: 0x3C
 * - Resolution: 72 x 40 pixels
 * - Column Offset: 28 (SSD1306 128x64 RAM mapping)
 */

#pragma once

#include <stdint.h>
#include <stdbool.h>
#include "esp_err.h"
#include "driver/i2c.h"

#define SSD1306_WIDTH         72
#define SSD1306_HEIGHT        40
#define SSD1306_PAGES         (SSD1306_HEIGHT / 8) // 5 pages
#define SSD1306_BUFFER_SIZE   (SSD1306_WIDTH * SSD1306_PAGES) // 360 bytes
#define SSD1306_COL_OFFSET    28 // RAM column shift for 72x40 panel

#define SSD1306_I2C_ADDR      0x3C
#define SSD1306_I2C_PORT      I2C_NUM_0
#define SSD1306_SDA_PIN       GPIO_NUM_5
#define SSD1306_SCL_PIN       GPIO_NUM_6
#define SSD1306_I2C_FREQ_HZ   400000

#define ESP32_BOOT_BUTTON_PIN GPIO_NUM_9

#ifdef __cplusplus
extern "C" {
#endif

esp_err_t ssd1306_init(i2c_port_t port, gpio_num_t sda_gpio, gpio_num_t scl_gpio);
void ssd1306_clear(void);
void ssd1306_draw_pixel(int x, int y, bool on);
void ssd1306_draw_rect(int x, int y, int w, int h, bool fill, bool on);
void ssd1306_draw_string(int x, int y, const char *str, bool invert);
void ssd1306_draw_string_scaled(int x, int y, const char *str, int scale_x, int scale_y, bool invert);
esp_err_t ssd1306_update(void);
esp_err_t ssd1306_set_display_on(bool on);
void ssd1306_blank(void);

// High-level role screens
void ssd1306_render_tx_screen(uint32_t packet_count, int channel);
void ssd1306_render_rx_screen(int8_t last_rssi, uint32_t csi_frame_count);

#ifdef __cplusplus
}
#endif
