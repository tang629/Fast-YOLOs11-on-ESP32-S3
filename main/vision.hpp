#pragma once

struct PersonHit {
    int x1;
    int y1;
    int x2;
    int y2;
    int cx;
    int cy;
    int width;
    int height;
    int score;
};

void vision_open_camera(void);
void vision_load(void);
void vision_stream_frame(void);
void vision_unload(void);
bool vision_loaded(void);
bool vision_grab(void);
bool vision_infer(PersonHit *hit);
bool vision_person(PersonHit *hit);
