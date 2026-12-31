idf_component_register(SRCS "main.c" "../../common/ssd1306.c"
                       INCLUDE_DIRS "." "../../common"
                       REQUIRES esp_wifi nvs_flash driver esp_timer esp_event esp_netif)
