/**
 * @file ssd1306.c
 * @brief Lightweight SSD1306 72x40 I2C OLED Driver for ESP-IDF
 */

#include "ssd1306.h"
#include <string.h>
#include <stdio.h>
#include "esp_log.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"

static const char *TAG = "SSD1306";

static i2c_port_t s_port = SSD1306_I2C_PORT;
static uint8_t s_framebuffer[SSD1306_BUFFER_SIZE];

// Compact 5x7 ASCII font table (ASCII 0x20 ' ' to 0x7E '~')
static const uint8_t font5x7[][5] = {
    {0x00, 0x00, 0x00, 0x00, 0x00}, // 0x20 ' '
    {0x00, 0x00, 0x5F, 0x00, 0x00}, // 0x21 '!'
    {0x00, 0x07, 0x00, 0x07, 0x00}, // 0x22 '"'
    {0x14, 0x7F, 0x14, 0x7F, 0x14}, // 0x23 '#'
    {0x24, 0x2A, 0x7F, 0x2A, 0x12}, // 0x24 '$'
    {0x23, 0x13, 0x08, 0x64, 0x62}, // 0x25 '%'
    {0x36, 0x49, 0x55, 0x22, 0x50}, // 0x26 '&'
    {0x00, 0x05, 0x03, 0x00, 0x00}, // 0x27 '''
    {0x00, 0x1C, 0x22, 0x41, 0x00}, // 0x28 '('
    {0x00, 0x41, 0x22, 0x1C, 0x00}, // 0x29 ')'
    {0x08, 0x2A, 0x1C, 0x2A, 0x08}, // 0x2A '*'
    {0x08, 0x08, 0x3E, 0x08, 0x08}, // 0x2B '+'
    {0x00, 0x50, 0x30, 0x00, 0x00}, // 0x2C ','
    {0x08, 0x08, 0x08, 0x08, 0x08}, // 0x2D '-'
    {0x00, 0x60, 0x60, 0x00, 0x00}, // 0x2E '.'
    {0x20, 0x10, 0x08, 0x04, 0x02}, // 0x2F '/'
    {0x3E, 0x51, 0x49, 0x45, 0x3E}, // 0x30 '0'
    {0x00, 0x42, 0x7F, 0x40, 0x00}, // 0x31 '1'
    {0x42, 0x61, 0x51, 0x49, 0x46}, // 0x32 '2'
    {0x21, 0x41, 0x45, 0x4B, 0x31}, // 0x33 '3'
    {0x18, 0x14, 0x12, 0x7F, 0x10}, // 0x34 '4'
    {0x27, 0x45, 0x45, 0x45, 0x39}, // 0x35 '5'
    {0x3C, 0x4A, 0x49, 0x49, 0x30}, // 0x36 '6'
    {0x01, 0x71, 0x09, 0x05, 0x03}, // 0x37 '7'
    {0x36, 0x49, 0x49, 0x49, 0x36}, // 0x38 '8'
    {0x06, 0x49, 0x49, 0x29, 0x1E}, // 0x39 '9'
    {0x00, 0x36, 0x36, 0x00, 0x00}, // 0x3A ':'
    {0x00, 0x56, 0x36, 0x00, 0x00}, // 0x3B ';'
    {0x08, 0x14, 0x22, 0x41, 0x00}, // 0x3C '<'
    {0x14, 0x14, 0x14, 0x14, 0x14}, // 0x3D '='
    {0x00, 0x41, 0x22, 0x14, 0x08}, // 0x3E '>'
    {0x02, 0x01, 0x51, 0x09, 0x06}, // 0x3F '?'
    {0x32, 0x49, 0x79, 0x41, 0x3E}, // 0x40 '@'
    {0x7E, 0x11, 0x11, 0x11, 0x7E}, // 0x41 'A'
    {0x7F, 0x49, 0x49, 0x49, 0x36}, // 0x42 'B'
    {0x3E, 0x41, 0x41, 0x41, 0x22}, // 0x43 'C'
    {0x7F, 0x41, 0x41, 0x22, 0x1C}, // 0x44 'D'
    {0x7F, 0x49, 0x49, 0x49, 0x41}, // 0x45 'E'
    {0x7F, 0x09, 0x09, 0x09, 0x01}, // 0x46 'F'
    {0x3E, 0x41, 0x49, 0x49, 0x7A}, // 0x47 'G'
    {0x7F, 0x08, 0x08, 0x08, 0x7F}, // 0x48 'H'
    {0x00, 0x41, 0x7F, 0x41, 0x00}, // 0x49 'I'
    {0x20, 0x40, 0x41, 0x3F, 0x01}, // 0x4A 'J'
    {0x7F, 0x08, 0x14, 0x22, 0x41}, // 0x4B 'K'
    {0x7F, 0x40, 0x40, 0x40, 0x40}, // 0x4C 'L'
    {0x7F, 0x02, 0x0C, 0x02, 0x7F}, // 0x4D 'M'
    {0x7F, 0x04, 0x08, 0x10, 0x7F}, // 0x4E 'N'
    {0x3E, 0x41, 0x41, 0x41, 0x3E}, // 0x4F 'O'
    {0x7F, 0x09, 0x09, 0x09, 0x06}, // 0x50 'P'
    {0x3E, 0x41, 0x51, 0x21, 0x5E}, // 0x51 'Q'
    {0x7F, 0x09, 0x19, 0x29, 0x46}, // 0x52 'R'
    {0x46, 0x49, 0x49, 0x49, 0x31}, // 0x53 'S'
    {0x01, 0x01, 0x7F, 0x01, 0x01}, // 0x54 'T'
    {0x3F, 0x40, 0x40, 0x40, 0x3F}, // 0x55 'U'
    {0x1F, 0x20, 0x40, 0x20, 0x1F}, // 0x56 'V'
    {0x3F, 0x40, 0x38, 0x40, 0x3F}, // 0x57 'W'
    {0x63, 0x14, 0x08, 0x14, 0x63}, // 0x58 'X'
    {0x07, 0x08, 0x70, 0x08, 0x07}, // 0x59 'Y'
    {0x61, 0x51, 0x49, 0x45, 0x43}, // 0x5A 'Z'
    {0x00, 0x7F, 0x41, 0x41, 0x00}, // 0x5B '['
    {0x02, 0x04, 0x08, 0x10, 0x20}, // 0x5C '\'
    {0x00, 0x41, 0x41, 0x7F, 0x00}, // 0x5D ']'
    {0x04, 0x02, 0x01, 0x02, 0x04}, // 0x5E '^'
    {0x40, 0x40, 0x40, 0x40, 0x40}, // 0x5F '_'
    {0x00, 0x01, 0x02, 0x04, 0x00}, // 0x60 '`'
    {0x20, 0x54, 0x54, 0x54, 0x78}, // 0x61 'a'
    {0x7F, 0x48, 0x44, 0x44, 0x38}, // 0x62 'b'
    {0x38, 0x44, 0x44, 0x44, 0x20}, // 0x63 'c'
    {0x38, 0x44, 0x44, 0x48, 0x7F}, // 0x64 'd'
    {0x38, 0x54, 0x54, 0x54, 0x18}, // 0x65 'e'
    {0x08, 0x7E, 0x09, 0x01, 0x02}, // 0x66 'f'
    {0x0C, 0x52, 0x52, 0x52, 0x3E}, // 0x67 'g'
    {0x7F, 0x08, 0x04, 0x04, 0x78}, // 0x68 'h'
    {0x00, 0x44, 0x7D, 0x40, 0x00}, // 0x69 'i'
    {0x20, 0x40, 0x44, 0x3D, 0x00}, // 0x6A 'j'
    {0x7F, 0x10, 0x28, 0x44, 0x00}, // 0x6B 'k'
    {0x00, 0x41, 0x7F, 0x40, 0x00}, // 0x6C 'l'
    {0x7C, 0x04, 0x18, 0x04, 0x78}, // 0x6D 'm'
    {0x7C, 0x08, 0x04, 0x04, 0x78}, // 0x6E 'n'
    {0x38, 0x44, 0x44, 0x44, 0x38}, // 0x6F 'o'
    {0x7C, 0x14, 0x14, 0x14, 0x08}, // 0x70 'p'
    {0x08, 0x14, 0x14, 0x18, 0x7C}, // 0x71 'q'
    {0x7C, 0x08, 0x04, 0x04, 0x08}, // 0x72 'r'
    {0x48, 0x54, 0x54, 0x54, 0x20}, // 0x73 's'
    {0x04, 0x3F, 0x44, 0x40, 0x20}, // 0x74 't'
    {0x3C, 0x40, 0x40, 0x20, 0x7C}, // 0x75 'u'
    {0x1C, 0x20, 0x40, 0x20, 0x1C}, // 0x76 'v'
    {0x3C, 0x40, 0x30, 0x40, 0x3C}, // 0x77 'w'
    {0x44, 0x28, 0x10, 0x28, 0x44}, // 0x78 'x'
    {0x0C, 0x50, 0x50, 0x50, 0x3C}, // 0x79 'y'
    {0x44, 0x64, 0x54, 0x4C, 0x44}, // 0x7A 'z'
    {0x00, 0x08, 0x36, 0x41, 0x00}, // 0x7B '{'
    {0x00, 0x00, 0x7F, 0x00, 0x00}, // 0x7C '|'
    {0x00, 0x41, 0x36, 0x08, 0x00}, // 0x7D '}'
    {0x08, 0x08, 0x2A, 0x1C, 0x08}  // 0x7E '~'
};

static esp_err_t ssd1306_send_cmd(uint8_t cmd) {
    i2c_cmd_handle_t handle = i2c_cmd_link_create();
    i2c_master_start(handle);
    i2c_master_write_byte(handle, (SSD1306_I2C_ADDR << 1) | I2C_MASTER_WRITE, true);
    i2c_master_write_byte(handle, 0x00, true); // Control byte: 0x00 = Command
    i2c_master_write_byte(handle, cmd, true);
    i2c_master_stop(handle);
    esp_err_t ret = i2c_master_cmd_begin(s_port, handle, pdMS_TO_TICKS(100));
    i2c_cmd_link_delete(handle);
    return ret;
}

static esp_err_t ssd1306_send_cmds(const uint8_t *cmds, size_t len) {
    i2c_cmd_handle_t handle = i2c_cmd_link_create();
    i2c_master_start(handle);
    i2c_master_write_byte(handle, (SSD1306_I2C_ADDR << 1) | I2C_MASTER_WRITE, true);
    i2c_master_write_byte(handle, 0x00, true);
    i2c_master_write(handle, cmds, len, true);
    i2c_master_stop(handle);
    esp_err_t ret = i2c_master_cmd_begin(s_port, handle, pdMS_TO_TICKS(100));
    i2c_cmd_link_delete(handle);
    return ret;
}

esp_err_t ssd1306_init(i2c_port_t port, gpio_num_t sda_gpio, gpio_num_t scl_gpio) {
    s_port = port;

    i2c_config_t conf = {
        .mode = I2C_MODE_MASTER,
        .sda_io_num = sda_gpio,
        .scl_io_num = scl_gpio,
        .sda_pullup_en = GPIO_PULLUP_ENABLE,
        .scl_pullup_en = GPIO_PULLUP_ENABLE,
        .master.clk_speed = SSD1306_I2C_FREQ_HZ,
    };
    esp_err_t err = i2c_param_config(s_port, &conf);
    if (err != ESP_OK) return err;

    err = i2c_driver_install(s_port, conf.mode, 0, 0, 0);
    if (err != ESP_OK && err != ESP_ERR_INVALID_STATE) {
        return err;
    }

    // Initialization sequence for SSD1306 72x40
    const uint8_t init_sequence[] = {
        0xAE,         // Display OFF
        0xD5, 0x80,   // Set Display Clock Divide Ratio
        0xA8, 0x27,   // Multiplex Ratio for 40 rows: 0x27 = 39 (1/40 duty)
        0xD3, 0x00,   // Display Offset: 0
        0x40,         // Start Line: 0
        0x8D, 0x14,   // Charge Pump Enable
        0x20, 0x00,   // Memory Addressing Mode: Horizontal
        0xA1,         // Segment Re-map (0xA1 = column 127 is SEG0)
        0xC8,         // COM Output Scan Direction (0xC8 = remap mode)
        0xDA, 0x12,   // COM Pins Config: Alternative
        0x81, 0xCF,   // Contrast: 0xCF
        0xD9, 0xF1,   // Pre-charge Period
        0xDB, 0x30,   // VCOMH Deselect Level
        0xA4,         // Output follows RAM
        0xA6,         // Normal Display (non-inverted)
        0xAF          // Display ON
    };

    err = ssd1306_send_cmds(init_sequence, sizeof(init_sequence));
    if (err != ESP_OK) {
        ESP_LOGE(TAG, "SSD1306 init commands failed: %s", esp_err_to_name(err));
        return err;
    }

    ssd1306_clear();
    return ssd1306_update();
}

void ssd1306_clear(void) {
    memset(s_framebuffer, 0, sizeof(s_framebuffer));
}

void ssd1306_draw_pixel(int x, int y, bool on) {
    if (x < 0 || x >= SSD1306_WIDTH || y < 0 || y >= SSD1306_HEIGHT) {
        return;
    }
    int page = y / 8;
    int bit = y % 8;
    int idx = page * SSD1306_WIDTH + x;

    if (on) {
        s_framebuffer[idx] |= (1 << bit);
    } else {
        s_framebuffer[idx] &= ~(1 << bit);
    }
}

void ssd1306_draw_rect(int x, int y, int w, int h, bool fill, bool on) {
    if (fill) {
        for (int i = 0; i < w; i++) {
            for (int j = 0; j < h; j++) {
                ssd1306_draw_pixel(x + i, y + j, on);
            }
        }
    } else {
        for (int i = 0; i < w; i++) {
            ssd1306_draw_pixel(x + i, y, on);
            ssd1306_draw_pixel(x + i, y + h - 1, on);
        }
        for (int j = 0; j < h; j++) {
            ssd1306_draw_pixel(x, y + j, on);
            ssd1306_draw_pixel(x + w - 1, y + j, on);
        }
    }
}

static void ssd1306_draw_char(int x, int y, char c, bool invert) {
    if (c < 0x20 || c > 0x7E) c = ' ';
    int font_idx = c - 0x20;

    for (int col = 0; col < 5; col++) {
        uint8_t line = font5x7[font_idx][col];
        for (int row = 0; row < 7; row++) {
            bool pixel_on = (line >> row) & 0x01;
            if (invert) pixel_on = !pixel_on;
            ssd1306_draw_pixel(x + col, y + row, pixel_on);
        }
    }
    // 1-pixel inter-character spacing column
    for (int row = 0; row < 7; row++) {
        ssd1306_draw_pixel(x + 5, y + row, invert ? true : false);
    }
}

void ssd1306_draw_string(int x, int y, const char *str, bool invert) {
    int cur_x = x;
    while (*str) {
        if (cur_x + 6 > SSD1306_WIDTH) break;
        ssd1306_draw_char(cur_x, y, *str++, invert);
        cur_x += 6;
    }
}

void ssd1306_draw_string_scaled(int x, int y, const char *str, int scale_x, int scale_y, bool invert) {
    int cur_x = x;
    while (*str) {
        char c = *str++;
        if (c < 0x20 || c > 0x7E) c = ' ';
        int font_idx = c - 0x20;

        for (int col = 0; col < 5; col++) {
            uint8_t line = font5x7[font_idx][col];
            for (int row = 0; row < 7; row++) {
                bool pixel_on = (line >> row) & 0x01;
                if (invert) pixel_on = !pixel_on;

                for (int sx = 0; sx < scale_x; sx++) {
                    for (int sy = 0; sy < scale_y; sy++) {
                        ssd1306_draw_pixel(cur_x + col * scale_x + sx, y + row * scale_y + sy, pixel_on);
                    }
                }
            }
        }
        // Spacing
        for (int sx = 0; sx < scale_x; sx++) {
            for (int sy = 0; sy < 7 * scale_y; sy++) {
                ssd1306_draw_pixel(cur_x + 5 * scale_x + sx, y + sy, invert ? true : false);
            }
        }
        cur_x += 6 * scale_x;
    }
}

esp_err_t ssd1306_update(void) {
    // Set RAM Window for 72x40:
    // Columns: 28 to 99 (offset 28)
    // Pages: 0 to 4
    uint8_t window_cmds[] = {
        0x21, SSD1306_COL_OFFSET, (uint8_t)(SSD1306_COL_OFFSET + SSD1306_WIDTH - 1), // 28 to 99
        0x22, 0, (uint8_t)(SSD1306_PAGES - 1)                                        // 0 to 4
    };
    esp_err_t err = ssd1306_send_cmds(window_cmds, sizeof(window_cmds));
    if (err != ESP_OK) return err;

    // Send Framebuffer in chunks of 128 bytes
    size_t remaining = SSD1306_BUFFER_SIZE;
    const uint8_t *ptr = s_framebuffer;

    while (remaining > 0) {
        size_t chunk = (remaining > 120) ? 120 : remaining;

        i2c_cmd_handle_t handle = i2c_cmd_link_create();
        i2c_master_start(handle);
        i2c_master_write_byte(handle, (SSD1306_I2C_ADDR << 1) | I2C_MASTER_WRITE, true);
        i2c_master_write_byte(handle, 0x40, true); // Control byte: 0x40 = Data stream
        i2c_master_write(handle, ptr, chunk, true);
        i2c_master_stop(handle);

        err = i2c_master_cmd_begin(s_port, handle, pdMS_TO_TICKS(100));
        i2c_cmd_link_delete(handle);
        if (err != ESP_OK) return err;

        ptr += chunk;
        remaining -= chunk;
    }

    return ESP_OK;
}

// -----------------------------------------------------------------------------
// High-Level Role Screens
// -----------------------------------------------------------------------------

void ssd1306_render_tx_screen(uint32_t packet_count, int channel) {
    ssd1306_clear();

    // Outer Brutalist Double Border
    ssd1306_draw_rect(0, 0, 72, 40, false, true);

    // Header Tag
    ssd1306_draw_string(7, 3, "ESP32  TX", false);

    // Inverted Bold Center Badge: [  SEND  ]
    ssd1306_draw_rect(6, 13, 60, 14, true, true);
    // Draw centered 1.5x/scaled text
    ssd1306_draw_string(18, 16, "SEND", true);

    // Footer stats
    char buf[16];
    snprintf(buf, sizeof(buf), "CH%d 100Hz", channel);
    ssd1306_draw_string(6, 29, buf, false);

    ssd1306_update();
}

void ssd1306_render_rx_screen(int8_t last_rssi, uint32_t csi_frame_count) {
    ssd1306_clear();

    // Outer Brutalist Border
    ssd1306_draw_rect(0, 0, 72, 40, false, true);

    // Header Tag
    ssd1306_draw_string(7, 3, "ESP32  RX", false);

    // Inverted Center Badge: [ RECEIVE ]
    ssd1306_draw_rect(4, 13, 64, 14, true, true);
    ssd1306_draw_string(9, 16, "RECEIVE", true);

    // Footer stats
    char buf[16];
    snprintf(buf, sizeof(buf), "CSI:52CH OK");
    ssd1306_draw_string(4, 29, buf, false);

    ssd1306_update();
}

esp_err_t ssd1306_set_display_on(bool on) {
    return ssd1306_send_cmd(on ? 0xAF : 0xAE);
}

void ssd1306_blank(void) {
    ssd1306_clear();
    ssd1306_update();
    ssd1306_set_display_on(false);
}
