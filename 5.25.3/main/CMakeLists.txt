set(srcs "main.c" "app_video.c" "app_lcd.c" "ai_inference.cpp")

idf_component_register(SRCS "${srcs}"
                       PRIV_INCLUDE_DIRS .
                       REQUIRES fall_v2_detect)
