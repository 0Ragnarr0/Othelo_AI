cmake_minimum_required(VERSION 3.16)
project(othello_hybrid_starter LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

add_executable(othello_app
    main.cpp
    board.cpp
    game.cpp
    python_bridge.cpp
)

target_include_directories(othello_app PRIVATE .)
