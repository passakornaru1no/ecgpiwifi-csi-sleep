/*
 * Lucid CSI System — ESP32-C3 Receiver Firmware (csi_rx)
 * Target: ESP32-C3 (ESP-IDF v5.1+)
 *
 * Role: CSI Harvester & Serial Bridge
 * Features:
 * - 0.42" I2C OLED (SSD1306 72x40 on SDA: GPIO 5, SCL: GPIO 6)
 * - Standby mode: OLED remains OFF / black by default
 * - BOOT button (GPIO 9) trigger: displays "RECEIVE" badge for 10 seconds, then returns to black
 * - Configures 2.4GHz Wi-Fi in Station Mode on Channel 11
 * - Promiscuous mode & ESP-NOW enabled for high-fidelity CSI capture
 * - Extracts 52 LLTF subcarrier I/Q values from 100Hz RF beacons
 * - Streams uncompressed raw CSI frames over high-speed USB Serial (921,600 baud) directly to Pi 5
 */

#include <stdio.h>
#include <string.h>
#include "esp_system.h"
#include "esp_wifi.h"
#include "esp_event.h"
#include "esp_log.h"
#include "nvs_flash.h"
#include "esp_now.h"
#include "esp_timer.h"
#include "driver/uart.h"
#include "driver/gpio.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "ssd1306.h"

#define WIFI_CHANNEL 11
#define SUBCARRIERS_COUNT 52
#define UART_PORT UART_NUM_0
#define UART_BAUD_RATE 921600
#define DISPLAY_TIMEOUT_MS 10000 // 10 seconds auto-sleep

static const char *TAG = "CSI_RX";
static uint8_t s_broadcast_mac[6] = {0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF};

static volatile uint32_t s_csi_frame_count = 0;
static volatile int8_t s_last_rssi = 0;

static volatile int64_t s_display_off_time_ms = 0;
static volatile bool s_display_active = false;

typedef struct {
    uint32_t seq;
    uint32_t timestamp_us;
    char payload[32];
} __attribute__((packed)) csi_packet_t;

static volatile uint32_t s_latest_tx_seq = 0;
static const uint8_t s_tx_mac[6] = {0x88, 0x56, 0xA6, 0x3A, 0xF9, 0xFC};
static volatile uint32_t s_promis_count = 0;
static volatile uint32_t s_espnow_cb_count = 0;
static volatile uint8_t s_dbg_mac[6] = {0};
static volatile uint8_t s_dbg_bytes[6] = {0};
static volatile uint16_t s_dbg_sig_len = 0;
static volatile uint8_t s_dbg_type = 99;

static void _wifi_promiscuous_rx_cb(void *buf, wifi_promiscuous_pkt_type_t type) {
    s_promis_count++;
    s_dbg_type = (uint8_t)type;
    const wifi_promiscuous_pkt_t *pkt = (const wifi_promiscuous_pkt_t *)buf;
    s_dbg_sig_len = pkt->rx_ctrl.sig_len;
    if (pkt->rx_ctrl.sig_len >= 16) {
        memcpy((void *)s_dbg_mac, &pkt->payload[10], 6);
        memcpy((void *)s_dbg_bytes, pkt->payload, 6);
    }
    const uint8_t *frame = pkt->payload;
    if (pkt->rx_ctrl.sig_len >= 36) {
        if (memcmp(&frame[10], s_tx_mac, 6) == 0 || (frame[24] == 0x7F && frame[25] == 0x18 && frame[26] == 0xFE && frame[27] == 0x34)) {
            uint32_t seq = *(const uint32_t *)&frame[32];
            s_latest_tx_seq = seq;
        }
    }
}

static void _esp_now_rx_cb(const esp_now_recv_info_t *esp_now_info, const uint8_t *data, int data_len) {
    s_espnow_cb_count++;
    if (data && data_len >= sizeof(uint32_t)) {
        const csi_packet_t *pkt = (const csi_packet_t *)data;
        s_latest_tx_seq = pkt->seq;
    }
}

static void _wifi_csi_cb(void *ctx, wifi_csi_info_t *info) {
    if (!info || !info->buf || info->len < 104) {
        return;
    }

    uint32_t ts_us = (uint32_t)esp_timer_get_time();
    int8_t rssi = info->rx_ctrl.rssi;
    int8_t *csi_raw = (int8_t *)info->buf;

    s_csi_frame_count++;
    s_last_rssi = rssi;

    // Determine sequence number from 802.11 vendor frame payload or ESP-NOW callback
    uint32_t seq = s_latest_tx_seq;
    if (info->payload && info->payload_len >= 8 + sizeof(uint32_t) && info->payload[0] == 0x7f) {
        const csi_packet_t *pkt = (const csi_packet_t *)(info->payload + 8);
        seq = pkt->seq;
        s_latest_tx_seq = seq;
    }

    // Buffer formatting for single-line high-speed serial streaming
    // Format: CSI_DATA,<seq>,<timestamp_us>,<rssi>,[i0,r0,i1,r1,...,i51,r51]\n
    char line_buf[1024];
    int offset = snprintf(line_buf, sizeof(line_buf), "CSI_DATA,%lu,%lu,%d,[",
                          (unsigned long)seq, (unsigned long)ts_us, rssi);

    // Extract first 52 subcarrier I/Q pairs (LLTF)
    for (int i = 0; i < SUBCARRIERS_COUNT; i++) {
        int8_t imag = csi_raw[i * 2];
        int8_t real = csi_raw[i * 2 + 1];

        if (i == SUBCARRIERS_COUNT - 1) {
            offset += snprintf(line_buf + offset, sizeof(line_buf) - offset, "%d,%d]\n", imag, real);
        } else {
            offset += snprintf(line_buf + offset, sizeof(line_buf) - offset, "%d,%d,", imag, real);
        }

        if (offset >= (int)sizeof(line_buf) - 16) {
            break;
        }
    }

    // Direct write to USB CDC serial console
    fputs(line_buf, stdout);
    fflush(stdout);
}

static void rx_ui_task(void *pvParameters) {
    uint8_t last_btn_state = 1;

    while (1) {
        int btn = gpio_get_level(ESP32_BOOT_BUTTON_PIN);
        int64_t now_ms = esp_timer_get_time() / 1000;

        // When pressing BOOT button (active low edge)
        if (btn == 0 && last_btn_state == 1) {
            ESP_LOGI(TAG, "BOOT button pressed on RX! Displaying RECEIVE for 10 seconds.");
            ssd1306_set_display_on(true);
            ssd1306_render_rx_screen(s_last_rssi, s_csi_frame_count);
            s_display_off_time_ms = now_ms + DISPLAY_TIMEOUT_MS;
            s_display_active = true;
        }
        last_btn_state = btn;

        // Check 10-second timeout
        if (s_display_active && now_ms >= s_display_off_time_ms) {
            ESP_LOGI(TAG, "10-second timeout reached. Blanking display to black.");
            ssd1306_blank();
            s_display_active = false;
        }

        vTaskDelay(pdMS_TO_TICKS(50));
    }
}

void app_main(void) {
    // 1. Configure High-Speed UART (921600 baud)
    uart_config_t uart_config = {
        .baud_rate = UART_BAUD_RATE,
        .data_bits = UART_DATA_8_BITS,
        .parity = UART_PARITY_DISABLE,
        .stop_bits = UART_STOP_BITS_1,
        .flow_ctrl = UART_HW_FLOWCTRL_DISABLE,
        .source_clk = UART_SCLK_DEFAULT,
    };
    ESP_ERROR_CHECK(uart_param_config(UART_PORT, &uart_config));
    ESP_ERROR_CHECK(uart_driver_install(UART_PORT, 4096, 0, 0, NULL, 0));

    // 2. Initialize GPIO 9 for BOOT button
    gpio_config_t btn_conf = {
        .pin_bit_mask = (1ULL << ESP32_BOOT_BUTTON_PIN),
        .mode = GPIO_MODE_INPUT,
        .pull_up_en = GPIO_PULLUP_ENABLE,
        .pull_down_en = GPIO_PULLDOWN_DISABLE,
        .intr_type = GPIO_INTR_DISABLE,
    };
    ESP_ERROR_CHECK(gpio_config(&btn_conf));

    // 3. Initialize 0.42" OLED Display & immediately blank to black
    esp_err_t ret = ssd1306_init(SSD1306_I2C_PORT, SSD1306_SDA_PIN, SSD1306_SCL_PIN);
    if (ret == ESP_OK) {
        ESP_LOGI(TAG, "0.42\" OLED initialized. Default state: black (screen off).");
        ssd1306_blank();
    } else {
        ESP_LOGE(TAG, "OLED initialization failed (%s)", esp_err_to_name(ret));
    }

    // 4. Initialize NVS
    ret = nvs_flash_init();
    if (ret == ESP_ERR_NVS_NO_FREE_PAGES || ret == ESP_ERR_NVS_NEW_VERSION_FOUND) {
        ESP_ERROR_CHECK(nvs_flash_erase());
        ret = nvs_flash_init();
    }
    ESP_ERROR_CHECK(ret);

    // 5. Initialize Wi-Fi
    ESP_ERROR_CHECK(esp_netif_init());
    ESP_ERROR_CHECK(esp_event_loop_create_default());
    wifi_init_config_t cfg = WIFI_INIT_CONFIG_DEFAULT();
    ESP_ERROR_CHECK(esp_wifi_init(&cfg));

    ESP_ERROR_CHECK(esp_wifi_set_mode(WIFI_MODE_STA));
    ESP_ERROR_CHECK(esp_wifi_start());

    // 6. Lock Channel 11 & Disable Power Saving
    ESP_ERROR_CHECK(esp_wifi_set_channel(WIFI_CHANNEL, WIFI_SECOND_CHAN_NONE));
    ESP_ERROR_CHECK(esp_wifi_set_ps(WIFI_PS_NONE));

    // 7. Enable Promiscuous Mode for CSI Ingestion
    wifi_promiscuous_filter_t filter = {
        .filter_mask = WIFI_PROMIS_FILTER_MASK_MGMT | WIFI_PROMIS_FILTER_MASK_DATA
    };
    ESP_ERROR_CHECK(esp_wifi_set_promiscuous_filter(&filter));
    ESP_ERROR_CHECK(esp_wifi_set_promiscuous_rx_cb(_wifi_promiscuous_rx_cb));
    ESP_ERROR_CHECK(esp_wifi_set_promiscuous(true));

    // 8. Initialize ESP-NOW on RX
    ESP_ERROR_CHECK(esp_now_init());
    ESP_ERROR_CHECK(esp_now_register_recv_cb(_esp_now_rx_cb));
    esp_now_peer_info_t peer_info = {
        .channel = WIFI_CHANNEL,
        .ifidx = WIFI_IF_STA,
        .encrypt = false,
    };
    memcpy(peer_info.peer_addr, s_broadcast_mac, 6);
    ESP_ERROR_CHECK(esp_now_add_peer(&peer_info));

    // 9. Configure & Enable CSI Extraction
    wifi_csi_config_t csi_config = {
        .lltf_en = true,
        .htltf_en = true,
        .stbc_htltf2_en = true,
        .ltf_merge_en = true,
        .channel_filter_en = true,
        .manu_scale = false,
        .shift = false,
    };
    ESP_ERROR_CHECK(esp_wifi_set_csi_config(&csi_config));
    ESP_ERROR_CHECK(esp_wifi_set_csi_rx_cb(_wifi_csi_cb, NULL));
    ESP_ERROR_CHECK(esp_wifi_set_csi(true));

    ESP_LOGI(TAG, "CSI Receiver initialized. Streaming at %d baud on Channel %d.", UART_BAUD_RATE, WIFI_CHANNEL);

    // 10. Launch UI Task
    xTaskCreate(rx_ui_task, "rx_ui", 2048, NULL, 5, NULL);
}
