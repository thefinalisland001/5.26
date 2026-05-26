#include "ai_inference.hpp"
#include "espdet_detect.hpp"
#include "dl_detect_define.hpp"
#include "dl_image_define.hpp"
#include "dl_image_draw.hpp"
#include "esp_log.h"
#include "esp_timer.h"
#include "esp_heap_caps.h"
#include "freertos/FreeRTOS.h"
#include "freertos/semphr.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <list>

/* --- model binary symbols (for flash size) --- */
#if CONFIG_ESPDET_DETECT_MODEL_IN_FLASH_RODATA
extern const uint8_t fall_v2_detect_espdl[] asm("_binary_fall_v2_detect_espdl_start");
extern const uint8_t fall_v2_detect_espdl_end[] asm("_binary_fall_v2_detect_espdl_end");
#endif

static ESPDetDetect *detector = nullptr;
static const char *TAG = "ai_inference";

/* --- shared detection results, protected by mutex --- */
static SemaphoreHandle_t results_mutex;
static std::list<dl::detect::result_t> latest_results;
static uint32_t latest_frame_seq = 0;
static bool results_valid = false;

/* --- coordinate mapping: AI 224×224 → LCD 600×600 crop centered in 1024×600 --- */
static constexpr int AI_W = 224;
static constexpr int AI_H = 224;
static constexpr int CROP_W = 600;
static constexpr int CROP_H = 600;
static constexpr int LCD_W = 1024;
static constexpr int LCD_H = 600;
static constexpr int CROP_OFFSET_X = (LCD_W - CROP_W) / 2; // 212
static constexpr int CROP_OFFSET_Y = (LCD_H - CROP_H) / 2; // 0
static constexpr float SCALE_X = (float)CROP_W / AI_W;
static constexpr float SCALE_Y = (float)CROP_H / AI_H;

/* --- inference timing stats --- */
static int64_t infer_time_min = INT64_MAX;
static int64_t infer_time_max = 0;
static int64_t infer_time_sum = 0;
static int infer_frame_count = 0;

esp_err_t ai_inference_init(void)
{
    /* --- heap before model load --- */
    size_t free_internal_before = heap_caps_get_free_size(MALLOC_CAP_INTERNAL);
    size_t free_psram_before = heap_caps_get_free_size(MALLOC_CAP_SPIRAM);
    int64_t t0 = esp_timer_get_time();

    detector = new ESPDetDetect(ESPDetDetect::ESPDET_PICO_224_224_FALL_V2, false);
    if (detector == nullptr) {
        ESP_LOGE(TAG, "Failed to create ESPDetDetect");
        return ESP_FAIL;
    }

    int64_t t1 = esp_timer_get_time();
    size_t free_internal_after = heap_caps_get_free_size(MALLOC_CAP_INTERNAL);
    size_t free_psram_after = heap_caps_get_free_size(MALLOC_CAP_SPIRAM);

    /* --- model storage info --- */
#if CONFIG_ESPDET_DETECT_MODEL_IN_FLASH_RODATA
    size_t model_flash_size = (size_t)(fall_v2_detect_espdl_end - fall_v2_detect_espdl);
    ESP_LOGI(TAG, "Model location: FLASH_RODATA, size: %u KB", model_flash_size / 1024);
#elif CONFIG_ESPDET_DETECT_MODEL_IN_FLASH_PARTITION
    ESP_LOGI(TAG, "Model location: FLASH_PARTITION (label: espdet_det)");
#else
    ESP_LOGI(TAG, "Model location: SDCARD");
#endif

    /* --- memory usage --- */
    int internal_delta = (int)(free_internal_before - free_internal_after);
    int psram_delta = (int)(free_psram_before - free_psram_after);
    ESP_LOGI(TAG, "Model load time: %.1f ms", (t1 - t0) / 1000.0);
    ESP_LOGI(TAG, "Memory used: internal=%d KB, PSRAM=%d KB, total=%d KB",
             internal_delta / 1024, psram_delta / 1024, (internal_delta + psram_delta) / 1024);
    ESP_LOGI(TAG, "Free heap after load: internal=%u KB, PSRAM=%u KB",
             free_internal_after / 1024, free_psram_after / 1024);

    /* --- model internal profile (per-layer memory breakdown) --- */
    dl::Model *raw = detector->get_raw_model();
    if (raw) {
        raw->profile_memory();
        auto mem_info = raw->get_memory_info();
        for (const auto &kv : mem_info) {
            ESP_LOGI(TAG, "  %s: internal=%u B, PSRAM=%u B",
                     kv.first.c_str(), kv.second.internal, kv.second.psram);
        }
    }

    results_mutex = xSemaphoreCreateMutex();
    ESP_LOGI(TAG, "ESPDetDetect model loaded");
    return ESP_OK;
}

void ai_inference_run(uint8_t *frame_data, int width, int height, uint32_t frame_seq)
{
    if (detector == nullptr) return;

    dl::image::img_t img;
    img.data = frame_data;
    img.width = width;
    img.height = height;
    img.pix_type = dl::image::DL_IMAGE_PIX_TYPE_RGB565LE;

    int64_t t0 = esp_timer_get_time();
    auto &results = detector->run(img);
    int64_t t1 = esp_timer_get_time();
    int64_t elapsed = t1 - t0;

    /* --- update running stats --- */
    infer_frame_count++;
    infer_time_sum += elapsed;
    if (elapsed < infer_time_min) infer_time_min = elapsed;
    if (elapsed > infer_time_max) infer_time_max = elapsed;

    if (results.empty()) {
        printf("[AI] no detection  (%.1f ms)\n", elapsed / 1000.0);
    } else {
        for (const auto &res : results) {
            const char *label = (res.category == 0) ? "fall" : "upright";
            printf("[AI] %s: score=%.2f box=[%d,%d,%d,%d]",
                   label, res.score, res.box[0], res.box[1], res.box[2], res.box[3]);
            if (!res.keypoint.empty()) {
                printf(" kp=");
                for (size_t i = 0; i < res.keypoint.size(); i += 2) {
                    printf("(%d,%d)", res.keypoint[i], res.keypoint[i + 1]);
                }
            }
            printf("  (%.1f ms)\n", elapsed / 1000.0);
        }
    }

    /* --- periodic stats summary every 50 frames --- */
    if (infer_frame_count >= 50) {
        printf("[AI-stats] frames=%d | min=%.1f ms  max=%.1f ms  avg=%.1f ms\n",
               infer_frame_count,
               infer_time_min / 1000.0,
               infer_time_max / 1000.0,
               (infer_time_sum / (double)infer_frame_count) / 1000.0);
        infer_time_min = INT64_MAX;
        infer_time_max = 0;
        infer_time_sum = 0;
        infer_frame_count = 0;
    }

    if (xSemaphoreTake(results_mutex, pdMS_TO_TICKS(10)) == pdTRUE) {
        latest_results = std::move(results);
        latest_frame_seq = frame_seq;
        results_valid = !latest_results.empty();
        xSemaphoreGive(results_mutex);
    }
}

void ai_inference_draw_on_lcd(uint8_t *lcd_data, int lcd_w, int lcd_h, uint32_t frame_seq)
{
    if (xSemaphoreTake(results_mutex, pdMS_TO_TICKS(5)) != pdTRUE) return;

    if (!results_valid) {
        xSemaphoreGive(results_mutex);
        return;
    }

    dl::image::img_t lcd_img;
    lcd_img.data = lcd_data;
    lcd_img.width = lcd_w;
    lcd_img.height = lcd_h;
#ifdef CONFIG_LCD_PIXEL_FORMAT_RGB565
    lcd_img.pix_type = dl::image::DL_IMAGE_PIX_TYPE_RGB565LE;
    static const std::vector<uint8_t> red   = {0x00, 0xF8}; // RGB565 0xF800 LE
    static const std::vector<uint8_t> green = {0xE0, 0x07}; // RGB565 0x07E0 LE
#else
    lcd_img.pix_type = dl::image::DL_IMAGE_PIX_TYPE_RGB888;
    static const std::vector<uint8_t> red   = {0x00, 0x00, 0xFF};
    static const std::vector<uint8_t> green = {0x00, 0xFF, 0x00};
#endif

    for (const auto &res : latest_results) {
        const auto &color = (res.category == 0) ? red : green;
        int x1 = CROP_OFFSET_X + (int)std::round(res.box[0] * SCALE_X);
        int y1 = CROP_OFFSET_Y + (int)std::round(res.box[1] * SCALE_Y);
        int x2 = CROP_OFFSET_X + (int)std::round(res.box[2] * SCALE_X);
        int y2 = CROP_OFFSET_Y + (int)std::round(res.box[3] * SCALE_Y);

        // Clamp to LCD bounds
        x1 = std::max(0, std::min(x1, LCD_W - 1));
        y1 = std::max(0, std::min(y1, LCD_H - 1));
        x2 = std::max(0, std::min(x2, LCD_W - 1));
        y2 = std::max(0, std::min(y2, LCD_H - 1));

        if (x2 > x1 && y2 > y1) {
            dl::image::draw_hollow_rectangle(lcd_img, x1, y1, x2, y2, color, 2);
        }

        // Keypoints
        if (!res.keypoint.empty()) {
            for (size_t i = 0; i + 1 < res.keypoint.size(); i += 2) {
                int kx = CROP_OFFSET_X + (int)std::round(res.keypoint[i] * SCALE_X);
                int ky = CROP_OFFSET_Y + (int)std::round(res.keypoint[i + 1] * SCALE_Y);
                kx = std::max(0, std::min(kx, LCD_W - 1));
                ky = std::max(0, std::min(ky, LCD_H - 1));
                dl::image::draw_point(lcd_img, kx, ky, color, 3);
            }
        }
    }

    xSemaphoreGive(results_mutex);
}
