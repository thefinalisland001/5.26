/*
 * SPDX-FileCopyrightText: 2024 Espressif Systems (Shanghai) CO LTD
 *
 * SPDX-License-Identifier: CC0-1.0
 */
#include "esp_err.h"
#include "esp_log.h"
#include "esp_video_init.h"
#include "esp_lcd_mipi_dsi.h"
#include "esp_lcd_panel_ops.h"
#include "esp_cache.h"
#include "esp_heap_caps.h"
#include "esp_private/esp_cache_private.h"
#include "esp_timer.h"
#include "driver/ppa.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "freertos/semphr.h"
#include "app_video.h"
#include "app_lcd.h"
#include "ai_inference.hpp"

#define ALIGN_UP(num, align) (((num) + ((align) - 1)) & ~((align) - 1))

#define AI_FRAME_W 224
#define AI_FRAME_H 224

static void camera_video_frame_operation(uint8_t *camera_buf, uint8_t camera_buf_index, uint32_t camera_buf_hes, uint32_t camera_buf_ves, size_t camera_buf_len, void *user_data);
static void ai_inference_task(void *arg);

static const char *TAG = "app_main";

static esp_lcd_panel_handle_t display_panel;
static ppa_client_handle_t ppa_srm_handle = NULL;
static size_t data_cache_line_size = 0;
static void *lcd_buffer[EXAMPLE_LCD_BUF_NUM];

/* --- AI inference --- */
static uint8_t *ai_buf[2];
static volatile int ai_read_idx = 0;
static volatile uint32_t ai_frame_seq = 0;
static SemaphoreHandle_t ai_frame_ready;

#if CONFIG_EXAMPLE_ENABLE_PRINT_FPS_RATE_VALUE
static int fps_count;
static int64_t start_time;
#endif

void app_main(void)
{
    // Initialize the LCD
    ESP_ERROR_CHECK(app_lcd_init(&display_panel));

    // Initialize the PPA
    ppa_client_config_t ppa_srm_config = {
        .oper_type = PPA_OPERATION_SRM,
    };
    ESP_ERROR_CHECK(ppa_register_client(&ppa_srm_config, &ppa_srm_handle));
    ESP_ERROR_CHECK(esp_cache_get_alignment(MALLOC_CAP_SPIRAM, &data_cache_line_size));

    // Initialize the video camera
    esp_err_t ret = app_video_main(NULL);
    if (ret != ESP_OK)
    {
        ESP_LOGE(TAG, "video main init failed with error 0x%x", ret);
        return;
    }

    // Open the video device
    int video_cam_fd0 = app_video_open(EXAMPLE_CAM_DEV_PATH, APP_VIDEO_FMT);
    if (video_cam_fd0 < 0)
    {
        ESP_LOGE(TAG, "video cam open failed");
        return;
    }

    // Get the LCD frame buffer
#if EXAMPLE_LCD_BUF_NUM == 2
    ESP_ERROR_CHECK(esp_lcd_dpi_panel_get_frame_buffer(display_panel, 2, &lcd_buffer[0], &lcd_buffer[1]));
#else
    ESP_ERROR_CHECK(esp_lcd_dpi_panel_get_frame_buffer(display_panel, 3, &lcd_buffer[0], &lcd_buffer[1], &lcd_buffer[2]));
#endif

    // Set the video buffer
#if CONFIG_EXAMPLE_USE_MEMORY_MAPPING
    ESP_LOGI(TAG, "Using map buffer");
    ESP_ERROR_CHECK(app_video_set_bufs(video_cam_fd0, EXAMPLE_CAM_BUF_NUM, NULL));
#else
    ESP_LOGI(TAG, "Using user defined buffer");
#if CONFIG_CAMERA_SC2336_MIPI_RAW8_1024x600_30FPS
    ESP_ERROR_CHECK(app_video_set_bufs(video_cam_fd0, EXAMPLE_CAM_BUF_NUM, (void *)lcd_buffer));
#else
    void *camera_buf[EXAMPLE_CAM_BUF_NUM];
    for (int i = 0; i < EXAMPLE_CAM_BUF_NUM; i++)
    {
        camera_buf[i] = heap_caps_aligned_calloc(data_cache_line_size, 1, app_video_get_buf_size(), MALLOC_CAP_SPIRAM);
    }
    ESP_ERROR_CHECK(app_video_set_bufs(video_cam_fd0, EXAMPLE_CAM_BUF_NUM, (void *)camera_buf));
#endif
#endif

    // --- AI: allocate ping-pong buffers ---
    size_t ai_buf_size = ALIGN_UP(AI_FRAME_W * AI_FRAME_H * 2, data_cache_line_size);
    ai_buf[0] = heap_caps_aligned_calloc(data_cache_line_size, 1, ai_buf_size, MALLOC_CAP_SPIRAM);
    ai_buf[1] = heap_caps_aligned_calloc(data_cache_line_size, 1, ai_buf_size, MALLOC_CAP_SPIRAM);
    assert(ai_buf[0] && ai_buf[1]);
    ai_frame_ready = xSemaphoreCreateBinary();

    // --- AI: init model ---
    ESP_ERROR_CHECK(ai_inference_init());

    // --- AI: launch task on core 1 (16 KB stack for C++ inference) ---
    xTaskCreatePinnedToCore(ai_inference_task, "ai", 16 * 1024, NULL, 3, NULL, 1);

    // Register the video frame operation callback
    ESP_ERROR_CHECK(app_video_register_frame_operation_cb(camera_video_frame_operation));

    // Start the camera stream task
    ESP_ERROR_CHECK(app_video_stream_task_start(video_cam_fd0, 0, NULL));

#if CONFIG_EXAMPLE_ENABLE_PRINT_FPS_RATE_VALUE
    start_time = esp_timer_get_time();
#endif
}

/* --- frame callback timing stats --- */
static int64_t cb_ppa1_sum = 0, cb_draw_sum = 0, cb_ppa2_sum = 0, cb_total_sum = 0;
static int cb_sample_count = 0;

static void camera_video_frame_operation(uint8_t *camera_buf, uint8_t camera_buf_index, uint32_t camera_buf_hes, uint32_t camera_buf_ves, size_t camera_buf_len, void *user_data)
{
    int64_t t_cb_start = esp_timer_get_time();

#if CONFIG_EXAMPLE_ENABLE_PRINT_FPS_RATE_VALUE
    fps_count++;
    if (fps_count == 50)
    {
        int64_t end_time = esp_timer_get_time();
        ESP_LOGI(TAG, "fps: %f", 1000000.0 / ((end_time - start_time) / 50.0));
        start_time = end_time;
        fps_count = 0;

        ESP_LOGI(TAG, "camera_buf_hes: %lu, camera_buf_ves: %lu, camera_buf_len: %d KB", camera_buf_hes, camera_buf_ves, camera_buf_len / 1024);
    }
#endif

    // --- 1) PPA: center-crop 600x600 → LCD ---
    const uint32_t crop_w = 600;
    const uint32_t crop_h = 600;

    int64_t t_ppa1 = esp_timer_get_time();

    ppa_srm_oper_config_t srm_config = {
        .in.buffer = camera_buf,
        .in.pic_w = camera_buf_hes,
        .in.pic_h = camera_buf_ves,
        .in.block_w = crop_w,
        .in.block_h = crop_h,
        .in.block_offset_x = (camera_buf_hes - crop_w) / 2,
        .in.block_offset_y = (camera_buf_ves - crop_h) / 2,
        .in.srm_cm = APP_VIDEO_FMT == APP_VIDEO_FMT_RGB565 ? PPA_SRM_COLOR_MODE_RGB565 : PPA_SRM_COLOR_MODE_RGB888,
        .out.buffer = lcd_buffer[camera_buf_index],
        .out.buffer_size = ALIGN_UP(EXAMPLE_LCD_H_RES * EXAMPLE_LCD_V_RES * (APP_VIDEO_FMT == APP_VIDEO_FMT_RGB565 ? 2 : 3), data_cache_line_size),
        .out.pic_w = EXAMPLE_LCD_H_RES,
        .out.pic_h = EXAMPLE_LCD_V_RES,
        .out.block_offset_x = (EXAMPLE_LCD_H_RES - crop_w) / 2,
        .out.block_offset_y = (EXAMPLE_LCD_V_RES - crop_h) / 2,
        .out.srm_cm = APP_VIDEO_FMT == APP_VIDEO_FMT_RGB565 ? PPA_SRM_COLOR_MODE_RGB565 : PPA_SRM_COLOR_MODE_RGB888,
        .rotation_angle = PPA_SRM_ROTATION_ANGLE_0,
        .scale_x = 1,
        .scale_y = 1,
        .mirror_x = 1,
        .mirror_y = 0,
        .rgb_swap = 0,
        .byte_swap = 0,
        .mode = PPA_TRANS_MODE_BLOCKING,
    };

    ESP_ERROR_CHECK(ppa_do_scale_rotate_mirror(ppa_srm_handle, &srm_config));
    int64_t t_ppa1_end = esp_timer_get_time();

    // Cache maintenance
    size_t lcd_buf_size = ALIGN_UP(EXAMPLE_LCD_H_RES * EXAMPLE_LCD_V_RES * (APP_VIDEO_FMT == APP_VIDEO_FMT_RGB565 ? 2 : 3), data_cache_line_size);

    uintptr_t buf_addr = (uintptr_t)lcd_buffer[camera_buf_index];
    uintptr_t aligned_addr = buf_addr & ~((uintptr_t)data_cache_line_size - 1);
    size_t aligned_size = ALIGN_UP(lcd_buf_size + (buf_addr - aligned_addr), data_cache_line_size);
    ESP_ERROR_CHECK(esp_cache_msync((void *)aligned_addr, aligned_size, ESP_CACHE_MSYNC_FLAG_DIR_M2C));

    uint32_t current_seq = ++ai_frame_seq;
    ai_inference_draw_on_lcd((uint8_t *)lcd_buffer[camera_buf_index], EXAMPLE_LCD_H_RES, EXAMPLE_LCD_V_RES, current_seq);

    ESP_ERROR_CHECK(esp_cache_msync(lcd_buffer[camera_buf_index], lcd_buf_size, ESP_CACHE_MSYNC_FLAG_DIR_C2M | ESP_CACHE_MSYNC_FLAG_UNALIGNED));

    ESP_ERROR_CHECK(esp_lcd_panel_draw_bitmap(display_panel, 0, 0, EXAMPLE_LCD_H_RES, EXAMPLE_LCD_V_RES, lcd_buffer[camera_buf_index]));
    int64_t t_draw_end = esp_timer_get_time();

    // --- 2) PPA: center-crop 600x600 + downscale to 224x224 → AI buffer ---
    int write_idx = 1 - ai_read_idx;

    ppa_srm_oper_config_t ai_srm = {
        .in.buffer = camera_buf,
        .in.pic_w = camera_buf_hes,
        .in.pic_h = camera_buf_ves,
        .in.block_w = crop_w,
        .in.block_h = crop_h,
        .in.block_offset_x = (camera_buf_hes - crop_w) / 2,
        .in.block_offset_y = (camera_buf_ves - crop_h) / 2,
        .in.srm_cm = PPA_SRM_COLOR_MODE_RGB565,
        .out.buffer = ai_buf[write_idx],
        .out.buffer_size = ALIGN_UP(AI_FRAME_W * AI_FRAME_H * 2, data_cache_line_size),
        .out.pic_w = AI_FRAME_W,
        .out.pic_h = AI_FRAME_H,
        .out.block_offset_x = 0,
        .out.block_offset_y = 0,
        .out.srm_cm = PPA_SRM_COLOR_MODE_RGB565,
        .scale_x = (float)AI_FRAME_W / crop_w,
        .scale_y = (float)AI_FRAME_H / crop_h,
        .mirror_x = 1,
        .mode = PPA_TRANS_MODE_BLOCKING,
    };

    ESP_ERROR_CHECK(ppa_do_scale_rotate_mirror(ppa_srm_handle, &ai_srm));
    int64_t t_ppa2_end = esp_timer_get_time();

    // Notify AI task
    xSemaphoreGive(ai_frame_ready);

    int64_t t_cb_end = esp_timer_get_time();

    /* --- update callback timing stats --- */
    cb_ppa1_sum += (t_ppa1_end - t_ppa1);
    cb_draw_sum += (t_draw_end - t_ppa1_end);
    cb_ppa2_sum += (t_ppa2_end - t_draw_end);
    cb_total_sum += (t_cb_end - t_cb_start);
    cb_sample_count++;

    if (cb_sample_count >= 50)
    {
        ESP_LOGI(TAG, "[CB-timing] PPA1(LCD)=%.1f ms  Draw+cache=%.1f ms  PPA2(AI)=%.1f ms  Total=%.1f ms",
                 (cb_ppa1_sum / (double)cb_sample_count) / 1000.0,
                 (cb_draw_sum / (double)cb_sample_count) / 1000.0,
                 (cb_ppa2_sum / (double)cb_sample_count) / 1000.0,
                 (cb_total_sum / (double)cb_sample_count) / 1000.0);
        cb_ppa1_sum = cb_draw_sum = cb_ppa2_sum = cb_total_sum = 0;
        cb_sample_count = 0;
    }
}

/* --- AI task timing stats --- */
static int64_t ai_wait_sum = 0, ai_total_sum = 0;
static int ai_sample_count = 0;
static int64_t ai_last_wake = 0;

static void ai_inference_task(void *arg)
{
    while (1)
    {
        xSemaphoreTake(ai_frame_ready, portMAX_DELAY);
        int64_t t_wake = esp_timer_get_time();

        // Track semaphore wait time (latency from last Give to this wake)
        int64_t wait_time = (ai_last_wake != 0) ? (t_wake - ai_last_wake) : 0;
        if (wait_time > 0 && wait_time < 1000000)
        { // filter outliers
            ai_wait_sum += wait_time;
        }

        uint32_t seq = ai_frame_seq;
        ai_read_idx = 1 - ai_read_idx;

        ai_inference_run(ai_buf[ai_read_idx], AI_FRAME_W, AI_FRAME_H, seq);
        int64_t t_done = esp_timer_get_time();
        ai_last_wake = t_wake;

        ai_total_sum += (t_done - t_wake);
        ai_sample_count++;

        if (ai_sample_count >= 50)
        {
            ESP_LOGI(TAG, "[AI-task] wait=%.1f ms  infer+draw=%.1f ms",
                     (ai_wait_sum / (double)ai_sample_count) / 1000.0,
                     (ai_total_sum / (double)ai_sample_count) / 1000.0);
            ai_wait_sum = ai_total_sum = 0;
            ai_sample_count = 0;
        }

        vTaskDelay(1);
    }
}
