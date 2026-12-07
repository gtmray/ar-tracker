#pragma once
#include <iostream>

#ifdef AR_DETECTOR_DEBUG
#define DBG(message)                                                                               \
    do {                                                                                           \
        std::cout << "[DEBUG] " << message << std::endl;                                           \
    } while (false)
#else
#define DBG(message)                                                                               \
    do {                                                                                           \
    } while (false)
#endif
