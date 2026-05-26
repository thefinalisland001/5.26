#pragma once
#include "esp_err.h"
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

esp_err_t ai_inference_init(void);
void ai_inference_run(uint8_t *frame_data, int width, int height, uint32_t frame_seq);
void ai_inference_draw_on_lcd(uint8_t *lcd_data, int lcd_w, int lcd_h, uint32_t frame_seq);

#ifdef __cplusplus
}
#endif
