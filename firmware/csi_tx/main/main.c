/*
 * Lucid CSI System — ESP32-C3 Transmitter Firmware (csi_tx)
 * Target: ESP32-C3 (ESP-IDF v5.1+)
 *
 * Role: RF Beacon / Transmitter
 * Features:
 * - 0.42" I2C OLED (SSD1306 72x40 on SDA: GPIO 5, SCL: GPIO 6)
 * - Standby mode: OLED remains OFF / black by default
 * - BOOT button (GPIO 9) trigger: displays "SEND" badge for 10 seconds, then returns to black
 * - Locks to 2.4GHz Wi-Fi Channel 11 (20MHz bandwidth)
 * - Emits uncompressed connectionless ESP-NOW packets at 100 Hz (every 10ms)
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
#include "driver/gpio.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "ssd1306.h"

#define WIFI_CHANNEL 11
#define PACKET_RATE_HZ 100
#define TIMER_INTERVAL_US (1000000 / PACKET_RATE_HZ) // 10,000 us = 10ms
#define DISPLAY_TIMEOUT_MS 10000 // 10 seconds auto-sleep

static const char *TAG = "CSI_TX";
static uint8_t s_broadcast_mac[6] = {0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF};
static volatile uint32_t s_packet_seq = 0;

static volatile int64_t s_display_off_time_ms = 0;
static volatile bool s_display_active = false;

typedef struct {
    uint32_t seq;
    uint32_t timestamp_us;
    char payload[32];
} __attribute__((packed)) csi_packet_t;

static void send_timer_cb(void *arg) {
    csi_packet_t pkt;
    pkt.seq = ++s_packet_seq;
    pkt.timestamp_us = (uint32_t)esp_timer_get_time();
    snprintf(pkt.payload, sizeof(pkt.payload), "LUCID_CSI_TX_BEACON");

    esp_err_t ret = esp_now_send(s_broadcast_mac, (uint8_t *)&pkt, sizeof(pkt));
    if (ret != ESP_OK) {
        ESP_LOGD(TAG, "ESP-NOW send error: %d", ret);
    }
}

static void tx_monitor_task(void *pvParameters) {
    uint8_t last_btn_state = 1;

    while (1) {
        int btn = gpio_get_level(ESP32_BOOT_BUTTON_PIN);
        int64_t now_ms = esp_timer_get_time() / 1000;

        // On button press (active low edge)
        if (btn == 0 && last_btn_state == 1) {
            ESP_LOGI(TAG, "BOOT button clicked! Waking OLED display for 10 seconds.");
            ssd1306_set_display_on(true);
            ssd1306_render_tx_screen(s_packet_seq, WIFI_CHANNEL);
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
    ESP_LOGI(TAG, "Starting ESP32-C3 CSI Transmitter...");

    // 1. Initialize NVS
    esp_err_t ret = nvs_flash_init();
    if (ret == ESP_ERR_NVS_NO_FREE_PAGES || ret == ESP_ERR_NVS_NEW_VERSION_FOUND) {
        ESP_ERROR_CHECK(nvs_flash_erase());
        ret = nvs_flash_init();
    }
    ESP_ERROR_CHECK(ret);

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
    ret = ssd1306_init(SSD1306_I2C_PORT, SSD1306_SDA_PIN, SSD1306_SCL_PIN);
    if (ret == ESP_OK) {
        ESP_LOGI(TAG, "0.42\" OLED initialized. Default state: black (screen off).");
        ssd1306_blank();
    } else {
        ESP_LOGE(TAG, "OLED initialization failed (%s)", esp_err_to_name(ret));
    }

    // 4. Initialize Netif & Wi-Fi
    ESP_ERROR_CHECK(esp_netif_init());
    ESP_ERROR_CHECK(esp_event_loop_create_default());
    wifi_init_config_t cfg = WIFI_INIT_CONFIG_DEFAULT();
    ESP_ERROR_CHECK(esp_wifi_init(&cfg));

    ESP_ERROR_CHECK(esp_wifi_set_mode(WIFI_MODE_STA));
    ESP_ERROR_CHECK(esp_wifi_start());

    // 5. Lock Channel 11 & Disable Power Saving
    ESP_ERROR_CHECK(esp_wifi_set_channel(WIFI_CHANNEL, WIFI_SECOND_CHAN_NONE));
    ESP_ERROR_CHECK(esp_wifi_set_ps(WIFI_PS_NONE));
    ESP_LOGI(TAG, "Wi-Fi initialized on Channel %d (PS disabled)", WIFI_CHANNEL);

    // 6. Initialize ESP-NOW
    ESP_ERROR_CHECK(esp_now_init());
    esp_now_peer_info_t peer_info = {
        .channel = WIFI_CHANNEL,
        .ifidx = WIFI_IF_STA,
        .encrypt = false,
    };
    memcpy(peer_info.peer_addr, s_broadcast_mac, 6);
    ESP_ERROR_CHECK(esp_now_add_peer(&peer_info));

    // 7. Start 100 Hz Transmission Timer
    const esp_timer_create_args_t timer_args = {
        .callback = &send_timer_cb,
        .name = "csi_100hz_tx"
    };
    esp_timer_handle_t timer;
    ESP_ERROR_CHECK(esp_timer_create(&timer_args, &timer));
    ESP_ERROR_CHECK(esp_timer_start_periodic(timer, TIMER_INTERVAL_US));

    ESP_LOGI(TAG, "CSI Transmitter active at %d Hz.", PACKET_RATE_HZ);

    // 8. Start Monitor Task for BOOT button & OLED 10-second timer
    xTaskCreate(tx_monitor_task, "tx_monitor", 2048, NULL, 5, NULL);
}
