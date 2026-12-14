#pragma once

enum class Stage {
    Sleep,
    Search,
    Track,
    Locate,
    Position,
};

Stage stage_sleep(void);
Stage stage_search(void);
Stage stage_track(void);
Stage stage_locate(void);
Stage stage_position(void);
